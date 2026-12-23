"""Telemetry ingestion HTTP routes (/api/v1/telemetry)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_ingestion_service
from app.ingestion.service import IngestionService
from app.models.schemas import IncidentRecord, TelemetryIngestRequest

router = APIRouter(prefix="/api/v1/telemetry", tags=["telemetry"])


@router.post(
    "/ingest",
    response_model=IncidentRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest or replay a multi-modal wildfire telemetry event",
)
async def ingest_telemetry(
    payload: TelemetryIngestRequest,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> IncidentRecord:
    """Normalize incoming telemetry, run false-positive screening, and persist the incident."""
    return await service.ingest(payload)
