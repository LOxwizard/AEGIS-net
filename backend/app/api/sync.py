"""Offline Edge Sync FIFO batch reconciliation route (/api/v1/sync/batch)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.agents.planner.governance import GovernanceService
from app.api.dependencies import get_governance_service
from app.core.errors import AegisError, ConflictError
from app.models.schemas import (
    ApprovalAction,
    ApprovalRequest,
    SyncActionResult,
    SyncBatchRequest,
    SyncBatchResponse,
)

router = APIRouter(prefix="/api/v1/sync", tags=["sync"])


@router.post(
    "/batch",
    response_model=SyncBatchResponse,
    summary="Idempotent FIFO reconciliation of queued offline IndexedDB actions",
)
async def sync_offline_batch(
    payload: SyncBatchRequest,
    governance_service: Annotated[GovernanceService, Depends(get_governance_service)],
) -> SyncBatchResponse:
    """Process queued Incident Commander actions in order with client_action_id idempotency."""
    results: list[SyncActionResult] = []
    synced_count = 0
    duplicate_count = 0
    conflict_count = 0

    for item in payload.actions:
        approval_req = ApprovalRequest(
            actor_id=item.actor_id,
            action=ApprovalAction(item.action_type.value),
            comments=item.comments,
            modified_actions=item.modified_actions,
            modified_rationale=item.modified_rationale,
            client_action_id=item.client_action_id,
        )
        try:
            outcome = await governance_service.review_plan(item.plan_id, approval_req)
            if outcome.idempotent_replay:
                duplicate_count += 1
                results.append(
                    SyncActionResult(
                        client_action_id=item.client_action_id,
                        status="duplicate_ignored",
                        http_status=200,
                        message="Action already processed; idempotent replay ignored.",
                        plan_id=outcome.plan.plan_id,
                        approval_status=outcome.plan.triage_decision.human_approval_status,
                    )
                )
            else:
                synced_count += 1
                results.append(
                    SyncActionResult(
                        client_action_id=item.client_action_id,
                        status="synced",
                        http_status=200,
                        message=f"Applied {item.action_type.value} to plan {item.plan_id}.",
                        plan_id=outcome.plan.plan_id,
                        approval_status=outcome.plan.triage_decision.human_approval_status,
                    )
                )
        except ConflictError as exc:
            conflict_count += 1
            results.append(
                SyncActionResult(
                    client_action_id=item.client_action_id,
                    status="conflict",
                    http_status=exc.status_code,
                    message=exc.message,
                    plan_id=item.plan_id,
                )
            )
        except AegisError as exc:
            results.append(
                SyncActionResult(
                    client_action_id=item.client_action_id,
                    status="error",
                    http_status=exc.status_code,
                    message=exc.message,
                    plan_id=item.plan_id,
                )
            )

    return SyncBatchResponse(
        processed_count=len(results),
        synced_count=synced_count,
        duplicate_count=duplicate_count,
        conflict_count=conflict_count,
        results=results,
    )
