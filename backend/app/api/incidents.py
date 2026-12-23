"""Incident query HTTP routes (/api/v1/incidents)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_incident_repo, get_simulation_repo, get_triage_repo
from app.core.errors import NotFoundError
from app.models.repositories import IncidentRepository, SimulationRepository, TriageRepository
from app.models.schemas import IncidentDetailResponse, IncidentListResponse

router = APIRouter(prefix="/api/v1/incidents", tags=["incidents"])


@router.get(
    "",
    response_model=IncidentListResponse,
    summary="List normalized wildfire incidents",
)
async def list_incidents(
    incident_repo: Annotated[IncidentRepository, Depends(get_incident_repo)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> IncidentListResponse:
    """Return persisted incidents ordered by most recently updated."""
    incidents = await incident_repo.list_all(limit=limit)
    return IncidentListResponse(incidents=incidents, total=len(incidents))


@router.get(
    "/{event_id}",
    response_model=IncidentDetailResponse,
    summary="Get full incident detail snapshot",
)
async def get_incident_detail(
    event_id: str,
    incident_repo: Annotated[IncidentRepository, Depends(get_incident_repo)],
    simulation_repo: Annotated[SimulationRepository, Depends(get_simulation_repo)],
    triage_repo: Annotated[TriageRepository, Depends(get_triage_repo)],
) -> IncidentDetailResponse:
    """Return an incident with its simulations and triage plans for Situation Room caching."""
    incident = await incident_repo.get(event_id)
    if incident is None:
        raise NotFoundError(
            f"Incident '{event_id}' not found.",
            code="INCIDENT_NOT_FOUND",
            details={"event_id": event_id},
        )
    simulations = await simulation_repo.list_for_event(event_id)
    triage_plans = await triage_repo.list_for_event(event_id)
    latest_simulation = simulations[-1] if simulations else None
    return IncidentDetailResponse(
        incident=incident,
        simulations=simulations,
        latest_simulation=latest_simulation,
        triage_plans=triage_plans,
    )
