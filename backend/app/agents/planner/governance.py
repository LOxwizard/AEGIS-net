"""Incident Commander Governance Gate & Audit State Machine (Domain-Safety Critical).

Enforces KB-APP-002 Rule 4:
  PENDING_VERIFICATION
    ├── APPROVE -> APPROVED
    ├── MODIFY  -> APPROVED_WITH_MODIFICATIONS (audit diff stored)
    └── REJECT  -> REVISION_REQUIRED + triggers Planner revision (new PENDING_VERIFICATION)
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.agents.planner.service import PlannerService
from app.core.errors import BadRequestError, ConflictError, NotFoundError
from app.core.events import IncidentEventBus
from app.core.logging import log_stage
from app.models.repositories import ApprovalAuditRepository, TriageRepository
from app.models.schemas import (
    ApprovalAction,
    ApprovalAuditRecord,
    ApprovalRequest,
    ApprovalResponse,
    HumanApprovalStatus,
    TriageGenerateRequest,
    TriagePlanRecord,
)


class GovernanceService:
    """Enforces human-in-the-loop Incident Commander approval and override transitions."""

    def __init__(
        self,
        *,
        triage_repo: TriageRepository,
        audit_repo: ApprovalAuditRepository,
        planner_service: PlannerService,
        event_bus: IncidentEventBus | None = None,
    ) -> None:
        self._triage_repo = triage_repo
        self._audit_repo = audit_repo
        self._planner_service = planner_service
        self._event_bus = event_bus

    async def review_plan(
        self,
        plan_id: str,
        request: ApprovalRequest,
    ) -> ApprovalResponse:
        """Process an Incident Commander APPROVE, MODIFY, or REJECT decision with audit trail."""
        started = time.perf_counter()

        # Idempotent Edge Sync check: never duplicate an already-processed client_action_id
        if request.client_action_id:
            existing_audit = await self._audit_repo.get_by_client_action_id(
                request.client_action_id
            )
            if existing_audit is not None:
                existing_plan = await self._triage_repo.get(existing_audit.plan_id)
                if existing_plan is not None:
                    return ApprovalResponse(
                        plan=existing_plan,
                        audit=existing_audit,
                        idempotent_replay=True,
                        revised_plan=None,
                    )

        plan = await self._triage_repo.get(plan_id)
        if plan is None:
            raise NotFoundError(
                f"Triage plan '{plan_id}' not found.",
                code="TRIAGE_PLAN_NOT_FOUND",
                details={"plan_id": plan_id},
            )

        current_status = plan.triage_decision.human_approval_status
        if current_status != HumanApprovalStatus.PENDING_VERIFICATION:
            raise ConflictError(
                f"Cannot apply '{request.action.value}' to plan '{plan_id}' "
                f"in state '{current_status.value}'. Only PENDING_VERIFICATION plans can "
                f"be reviewed.",
                code="INVALID_STATE_TRANSITION",
                details={
                    "plan_id": plan_id,
                    "current_status": current_status.value,
                    "requested_action": request.action.value,
                },
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        modifications: dict[str, Any] | None = None
        new_actions: list[str] | None = None
        new_rationale: str | None = None
        revised_plan: TriagePlanRecord | None = None

        if request.action == ApprovalAction.APPROVE:
            target_status = HumanApprovalStatus.APPROVED
        elif request.action == ApprovalAction.MODIFY:
            if request.modified_actions is None and not (request.modified_rationale or "").strip():
                raise BadRequestError(
                    "MODIFY action requires 'modified_actions' or 'modified_rationale'.",
                    code="MODIFICATIONS_REQUIRED",
                    details={"plan_id": plan_id},
                )
            target_status = HumanApprovalStatus.APPROVED_WITH_MODIFICATIONS
            modifications = {
                "before": {
                    "recommended_actions": plan.triage_decision.recommended_actions,
                    "explainable_rationale": plan.triage_decision.explainable_rationale,
                },
                "after": {
                    "recommended_actions": (
                        request.modified_actions
                        if request.modified_actions is not None
                        else plan.triage_decision.recommended_actions
                    ),
                    "explainable_rationale": (
                        request.modified_rationale.strip()
                        if request.modified_rationale
                        else plan.triage_decision.explainable_rationale
                    ),
                },
            }
            new_actions = modifications["after"]["recommended_actions"]
            new_rationale = modifications["after"]["explainable_rationale"]
        else:
            if not request.comments.strip():
                raise BadRequestError(
                    "REJECT / OVERRIDE action requires non-empty Incident Commander comments.",
                    code="COMMENTS_REQUIRED_FOR_REJECT",
                    details={"plan_id": plan_id},
                )
            target_status = HumanApprovalStatus.REVISION_REQUIRED

        updated_plan = await self._triage_repo.update_governance_state(
            plan_id=plan_id,
            status=target_status,
            updated_at=now_iso,
            recommended_actions=new_actions,
            explainable_rationale=new_rationale,
        )
        assert updated_plan is not None

        audit = ApprovalAuditRecord(
            audit_id=f"AUD-{uuid.uuid4().hex[:8].upper()}",
            plan_id=plan_id,
            actor_id=request.actor_id,
            action=request.action,
            comments=request.comments,
            modifications=modifications,
            client_action_id=request.client_action_id,
            created_at=now_iso,
        )
        await self._audit_repo.create(audit)

        if request.action == ApprovalAction.REJECT:
            revised_plan = await self._planner_service.generate_triage(
                plan.event_id,
                TriageGenerateRequest(
                    sim_id=plan.sim_id,
                    commander_feedback=request.comments,
                ),
                revision_number=plan.revision_number + 1,
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        log_stage(
            event_id=plan.event_id,
            stage="ic_governance",
            elapsed_ms=elapsed_ms,
            plan_id=plan_id,
            action=request.action.value,
            new_status=target_status.value,
            actor_id=request.actor_id,
        )
        if self._event_bus is not None:
            await self._event_bus.publish(
                event_type=(
                    "plan_revised" if request.action == ApprovalAction.REJECT else "plan_approved"
                ),
                event_id=plan.event_id,
                payload={
                    "plan_id": plan_id,
                    "action": request.action.value,
                    "actor_id": request.actor_id,
                    "status": target_status.value,
                    "revised_plan_id": revised_plan.plan_id if revised_plan else None,
                },
            )

        return ApprovalResponse(
            plan=updated_plan,
            audit=audit,
            idempotent_replay=False,
            revised_plan=revised_plan,
        )
