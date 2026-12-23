"""Multi-modal ingestion orchestration service."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from app.core.config import Settings
from app.core.logging import log_stage
from app.ingestion.adapters import MultiModalAdapterHub
from app.ingestion.normalizer import generate_event_id, normalize_telemetry
from app.ingestion.screening import screen_wildfire_telemetry
from app.models.repositories import IncidentRepository
from app.models.schemas import IncidentRecord, TelemetryIngestRequest


class IngestionService:
    """Normalizes, screens, and persists incoming wildfire telemetry events."""

    def __init__(
        self,
        *,
        incident_repo: IncidentRepository,
        settings: Settings,
    ) -> None:
        self._incident_repo = incident_repo
        self._adapters = MultiModalAdapterHub(settings)

    async def ingest(self, request: TelemetryIngestRequest) -> IncidentRecord:
        """Ingest a direct telemetry payload or replay a deterministic offline scenario."""
        started = time.perf_counter()
        now_iso = datetime.now(timezone.utc).isoformat()

        if request.scenario_id:
            (
                scenario_event_id,
                raw_telemetry,
                sources,
                source_metadata,
                freshness,
            ) = await self._adapters.load_replay_scenario(request.scenario_id)
            event_id = request.event_id or scenario_event_id
            if request.telemetry is not None:
                raw_telemetry = request.telemetry
            if request.data_freshness is not None:
                freshness = request.data_freshness
        else:
            assert request.telemetry is not None
            raw_telemetry = request.telemetry
            event_id = request.event_id or generate_event_id()
            sources, source_metadata, freshness = await self._adapters.build_direct_provenance(
                sources=request.sources,
                requested_freshness=request.data_freshness,
            )

        normalized = normalize_telemetry(raw_telemetry)
        decision = screen_wildfire_telemetry(normalized)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record = IncidentRecord(
            event_id=event_id,
            ingested_at=now_iso,
            data_freshness=freshness,
            screening_status=decision.status,
            screening_reason=decision.reason,
            telemetry=normalized,
            sources=sources,
            source_metadata=source_metadata,
            updated_at=now_iso,
            elapsed_ms=round(elapsed_ms, 2),
        )
        await self._incident_repo.upsert(record)
        log_stage(
            event_id=event_id,
            stage="ingestion",
            elapsed_ms=elapsed_ms,
            screening_status=decision.status.value,
            data_freshness=freshness.value,
        )
        return record
