"""Broadcaster Agent service with hard IC approval guard and SQLite retry buffer.

Domain-Safety Critical Module (KB-APP-002 Rule 4 & backend/AGENTS.md Section 3.4-3.5):
- Hard Dispatch Guard refuses to format or queue alerts unless the linked triage plan
  has persisted status APPROVED or APPROVED_WITH_MODIFICATIONS AND a persisted
  Incident Commander approval audit entry with actor_id and timestamp.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from app.agents.broadcaster.formatters import format_broadcast_channels
from app.core.errors import ConflictError, NotFoundError
from app.core.events import IncidentEventBus
from app.core.logging import log_stage
from app.models.repositories import (
    ApprovalAuditRepository,
    BroadcastRepository,
    IncidentRepository,
    SimulationRepository,
    TriageRepository,
)
from app.models.schemas import (
    ApprovalAction,
    BroadcastChannel,
    BroadcastDeliveryRecord,
    BroadcastDispatchRequest,
    BroadcastDispatchResponse,
    DeliveryStatus,
    HumanApprovalStatus,
    RetryFlushResponse,
)

DISPATCHABLE_STATUSES = {
    HumanApprovalStatus.APPROVED,
    HumanApprovalStatus.APPROVED_WITH_MODIFICATIONS,
}


class BroadcasterService:
    """Formats approved triage plans into 4 alert channels with durable retry recovery."""

    def __init__(
        self,
        *,
        incident_repo: IncidentRepository,
        simulation_repo: SimulationRepository,
        triage_repo: TriageRepository,
        audit_repo: ApprovalAuditRepository,
        broadcast_repo: BroadcastRepository,
        event_bus: IncidentEventBus | None = None,
    ) -> None:
        self._incident_repo = incident_repo
        self._simulation_repo = simulation_repo
        self._triage_repo = triage_repo
        self._audit_repo = audit_repo
        self._broadcast_repo = broadcast_repo
        self._event_bus = event_bus

    async def dispatch(
        self,
        plan_id: str,
        request: BroadcastDispatchRequest | None = None,
    ) -> BroadcastDispatchResponse:
        """Enforce hard approval guard, format 4 channels, and persist delivery records."""
        started = time.perf_counter()
        req = request or BroadcastDispatchRequest()

        plan = await self._triage_repo.get(plan_id)
        if plan is None:
            raise NotFoundError(
                f"Triage plan '{plan_id}' not found.",
                code="TRIAGE_PLAN_NOT_FOUND",
                details={"plan_id": plan_id},
            )

        status = plan.triage_decision.human_approval_status
        if status not in DISPATCHABLE_STATUSES:
            raise ConflictError(
                f"Cannot dispatch alerts while plan is {status.value}.",
                code="APPROVAL_REQUIRED",
                details={"plan_id": plan_id, "current_status": status.value},
            )

        audits = await self._audit_repo.list_for_plan(plan_id)
        valid_approval = any(
            entry.action in {ApprovalAction.APPROVE, ApprovalAction.MODIFY}
            and bool(entry.actor_id.strip())
            and bool(entry.created_at.strip())
            for entry in audits
        )
        if not valid_approval:
            raise ConflictError(
                f"Cannot dispatch alerts for plan '{plan_id}': missing persisted Incident "
                f"Commander approval audit record.",
                code="APPROVAL_AUDIT_MISSING",
                details={"plan_id": plan_id},
            )

        incident = await self._incident_repo.get(plan.event_id)
        if incident is None:
            raise NotFoundError(
                f"Incident '{plan.event_id}' not found.",
                code="INCIDENT_NOT_FOUND",
                details={"event_id": plan.event_id},
            )

        simulation = await self._simulation_repo.get(plan.sim_id)
        if simulation is None:
            raise NotFoundError(
                f"Simulation '{plan.sim_id}' not found.",
                code="SIMULATION_NOT_FOUND",
                details={"sim_id": plan.sim_id},
            )

        channels = format_broadcast_channels(
            plan=plan,
            incident=incident,
            simulation=simulation,
        )

        channel_payload_map: list[tuple[BroadcastChannel, dict]] = [
            (BroadcastChannel.CIVIL_SIREN, channels.civil_siren.model_dump(mode="json")),
            (BroadcastChannel.WEA_MOBILE, channels.wea_mobile.model_dump(mode="json")),
            (BroadcastChannel.EAS_CAP, channels.eas_cap.model_dump(mode="json")),
            (BroadcastChannel.TACTICAL_JSON, channels.tactical_json.model_dump(mode="json")),
        ]

        failed_set = set(req.simulate_transient_failure_channels)
        now_iso = datetime.now(timezone.utc).isoformat()
        deliveries: list[BroadcastDeliveryRecord] = []

        for channel, payload_dict in channel_payload_map:
            if channel in failed_set:
                delivery_status = DeliveryStatus.RETRYING
                last_error: str | None = (
                    f"Simulated transient outage on {channel.value}; queued in retry buffer."
                )
            else:
                delivery_status = DeliveryStatus.DELIVERED
                last_error = None

            delivery = BroadcastDeliveryRecord(
                delivery_id=f"DLV-{uuid.uuid4().hex[:8].upper()}",
                plan_id=plan_id,
                channel=channel,
                payload=payload_dict,
                status=delivery_status,
                attempts=1,
                last_error=last_error,
                updated_at=now_iso,
            )
            await self._broadcast_repo.create(delivery)
            deliveries.append(delivery)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        log_stage(
            event_id=plan.event_id,
            stage="broadcaster_dispatch",
            elapsed_ms=elapsed_ms,
            plan_id=plan_id,
            delivered=sum(1 for d in deliveries if d.status == DeliveryStatus.DELIVERED),
            retrying=sum(1 for d in deliveries if d.status == DeliveryStatus.RETRYING),
        )
        if self._event_bus is not None:
            await self._event_bus.publish(
                event_type="broadcast_dispatched",
                event_id=plan.event_id,
                payload={
                    "plan_id": plan_id,
                    "channels": [d.channel.value for d in deliveries],
                    "statuses": {d.channel.value: d.status.value for d in deliveries},
                },
            )

        return BroadcastDispatchResponse(
            plan_id=plan_id,
            event_id=plan.event_id,
            approval_status=status,
            channels=channels,
            deliveries=deliveries,
            elapsed_ms=round(elapsed_ms, 2),
        )

    async def flush_retry_buffer(self) -> RetryFlushResponse:
        """Flush all queued or retrying outbound alert deliveries to 100% delivery."""
        pending = await self._broadcast_repo.list_pending_retries()
        now_iso = datetime.now(timezone.utc).isoformat()
        updated_records: list[BroadcastDeliveryRecord] = []

        for item in pending:
            updated = await self._broadcast_repo.update_status(
                delivery_id=item.delivery_id,
                status=DeliveryStatus.DELIVERED,
                attempts=item.attempts + 1,
                last_error=None,
                updated_at=now_iso,
            )
            if updated is not None:
                updated_records.append(updated)

        remaining = await self._broadcast_repo.list_pending_retries()
        return RetryFlushResponse(
            flushed_count=len(pending),
            delivered_count=len(updated_records),
            remaining_pending=len(remaining),
            deliveries=updated_records,
        )
