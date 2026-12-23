"""Planner Agent explainable SOP RAG triage service (Domain-Safety Critical)."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from app.agents.planner.faiss_store import LocalFAISSSOPStore
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.core.events import IncidentEventBus
from app.core.logging import log_stage
from app.models.repositories import IncidentRepository, SimulationRepository, TriageRepository
from app.models.schemas import (
    ComparisonStatus,
    HumanApprovalStatus,
    IncidentRecord,
    ScreeningStatus,
    SimulationRecord,
    ThreatLevel,
    TriageDecision,
    TriageGenerateRequest,
    TriagePlanRecord,
)


class PlannerService:
    """Generates explainable SOP-backed triage plans initialized in PENDING_VERIFICATION."""

    def __init__(
        self,
        *,
        incident_repo: IncidentRepository,
        simulation_repo: SimulationRepository,
        triage_repo: TriageRepository,
        sop_store: LocalFAISSSOPStore,
        event_bus: IncidentEventBus | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._incident_repo = incident_repo
        self._simulation_repo = simulation_repo
        self._triage_repo = triage_repo
        self._sop_store = sop_store
        self._event_bus = event_bus
        self._settings = settings

    async def generate_triage(
        self,
        event_id: str,
        request: TriageGenerateRequest | None = None,
        *,
        revision_number: int | None = None,
    ) -> TriagePlanRecord:
        """Retrieve relevant local FAISS SOP chunks and emit a PENDING_VERIFICATION plan."""
        started = time.perf_counter()
        req = request or TriageGenerateRequest()

        incident = await self._incident_repo.get(event_id)
        if incident is None:
            raise NotFoundError(
                f"Incident '{event_id}' not found.",
                code="INCIDENT_NOT_FOUND",
                details={"event_id": event_id},
            )

        if incident.screening_status == ScreeningStatus.FILTERED_FALSE_POSITIVE:
            raise ConflictError(
                f"Cannot generate evacuation triage plan for filtered false-positive "
                f"incident '{event_id}'.",
                code="FALSE_POSITIVE_INCIDENT",
                details={"event_id": event_id},
            )

        simulation = await self._resolve_simulation(event_id, req.sim_id)
        existing_plans = await self._triage_repo.list_for_event(event_id)
        rev_num = revision_number if revision_number is not None else len(existing_plans) + 1

        query_text = self._build_sop_query(
            incident=incident,
            simulation=simulation,
            commander_feedback=req.commander_feedback,
        )
        retrieved_sops, candidate_actions = self._sop_store.query(query_text, top_k=req.top_k)

        triage_threat_label = self._classify_triage_threat(incident, simulation)
        rationale = self._compose_rationale(
            incident=incident,
            simulation=simulation,
            threat_label=triage_threat_label,
            retrieved_sops=retrieved_sops,
            commander_feedback=req.commander_feedback,
        )

        # Keep concise top recommended actions aligned with retrieved SOPs
        actions = (
            candidate_actions[:4]
            if candidate_actions
            else ["Maintain active monitoring and await Incident Commander verification."]
        )
        if req.commander_feedback:
            actions.append(f"Incorporate IC revision directive: {req.commander_feedback.strip()}")

        now_iso = datetime.now(timezone.utc).isoformat()
        plan_id = f"PLAN-{event_id}-{rev_num:02d}-{uuid.uuid4().hex[:4].upper()}"
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        record = TriagePlanRecord(
            plan_id=plan_id,
            event_id=event_id,
            sim_id=simulation.sim_id,
            revision_number=rev_num,
            triage_decision=TriageDecision(
                threat_level=triage_threat_label,
                calculated_ros_m_per_s=simulation.ros_m_per_s,
                retrieved_sops=retrieved_sops,
                explainable_rationale=rationale,
                recommended_actions=actions,
                human_approval_status=HumanApprovalStatus.PENDING_VERIFICATION,
            ),
            created_at=now_iso,
            updated_at=now_iso,
            elapsed_ms=round(elapsed_ms, 2),
        )
        await self._triage_repo.create(record)

        log_stage(
            event_id=event_id,
            stage="planner_triage",
            elapsed_ms=elapsed_ms,
            plan_id=plan_id,
            sim_id=simulation.sim_id,
            threat_level=triage_threat_label,
            sop_count=len(retrieved_sops),
        )
        if self._event_bus is not None:
            await self._event_bus.publish(
                event_type="triage_generated",
                event_id=event_id,
                payload={
                    "plan_id": plan_id,
                    "sim_id": simulation.sim_id,
                    "revision_number": rev_num,
                    "threat_level": triage_threat_label,
                    "human_approval_status": HumanApprovalStatus.PENDING_VERIFICATION.value,
                },
            )
        return record

    async def _resolve_simulation(self, event_id: str, sim_id: str | None) -> SimulationRecord:
        if sim_id is not None:
            sim = await self._simulation_repo.get(sim_id)
            if sim is None or sim.event_id != event_id:
                raise NotFoundError(
                    f"Simulation '{sim_id}' not found for incident '{event_id}'.",
                    code="SIMULATION_NOT_FOUND",
                    details={"event_id": event_id, "sim_id": sim_id},
                )
            return sim

        simulations = await self._simulation_repo.list_for_event(event_id)
        if not simulations:
            raise ConflictError(
                f"No simulation exists for incident '{event_id}'. "
                f"Run /api/v1/simulations/run before generating triage.",
                code="SIMULATION_REQUIRED",
                details={"event_id": event_id},
            )
        return simulations[-1]

    @staticmethod
    def _build_sop_query(
        *,
        incident: IncidentRecord,
        simulation: SimulationRecord,
        commander_feedback: str | None,
    ) -> str:
        t = incident.telemetry
        parts = [
            f"fuel {t.fuel_type}",
            f"wind {t.wind_vector.speed_kmh:.1f} km/h",
            f"humidity {t.relative_humidity_pct:.1f}%",
            f"ros {simulation.ros_m_per_s:.2f} m/s",
            f"threat {simulation.threat_level.value}",
            f"comparison {simulation.comparison_status.value}",
        ]
        if t.wind_vector.speed_kmh > 25.0 and t.relative_humidity_pct < 20.0:
            parts.append("mandatory downwind evacuation trigger siren wea")
        if simulation.comparison_status == ComparisonStatus.CRITICAL_UNDERESTIMATED:
            parts.append("critical_underestimated overshoot acceleration re-simulate escalation")
        if commander_feedback:
            parts.append(f"commander feedback {commander_feedback}")
        return " ".join(parts)

    @staticmethod
    def _classify_triage_threat(
        incident: IncidentRecord,
        simulation: SimulationRecord,
    ) -> str:
        t = incident.telemetry
        high_wind_dry_brush = (
            t.wind_vector.speed_kmh > 25.0
            and t.relative_humidity_pct < 20.0
            and any(k in t.fuel_type.lower() for k in ("brush", "chaparral"))
        )
        if (
            simulation.threat_level == ThreatLevel.LEVEL_3_CRITICAL
            or simulation.comparison_status == ComparisonStatus.CRITICAL_UNDERESTIMATED
            or high_wind_dry_brush
        ):
            return "CRITICAL_EVACUATION"
        if simulation.threat_level == ThreatLevel.LEVEL_2_MODERATE:
            return "MODERATE_CONTAINMENT"
        return "LOW_MONITORING"

    @staticmethod
    def _compose_rationale(
        *,
        incident: IncidentRecord,
        simulation: SimulationRecord,
        threat_label: str,
        retrieved_sops: list,
        commander_feedback: str | None,
    ) -> str:
        t = incident.telemetry
        primary = retrieved_sops[0] if retrieved_sops else None
        citation = (
            f"{primary.doc_id} (chunk {primary.chunk_id}: {primary.title})"
            if primary is not None
            else "No SOP matched"
        )
        delta_note = (
            f" Delta-T comparison status is {simulation.comparison_status.value}."
            if simulation.comparison_status != ComparisonStatus.PENDING
            else ""
        )
        feedback_note = (
            f" Revised per Incident Commander guidance: '{commander_feedback.strip()}'."
            if commander_feedback
            else ""
        )
        return (
            f"Matched sample SOP {citation}. Observed conditions: {t.fuel_type}, "
            f"wind {t.wind_vector.speed_kmh:.1f} km/h @ {t.wind_vector.direction_deg:.0f} deg, "
            f"relative humidity {t.relative_humidity_pct:.1f}%, Rothermel ROS "
            f"{simulation.ros_m_per_s:.2f} m/s -> classified as {threat_label}.{delta_note}"
            f"{feedback_note} Status initialized to PENDING_VERIFICATION awaiting Incident "
            f"Commander review (capstone sample SOP — not an official life-safety directive)."
        )
