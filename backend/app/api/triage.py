"""Planner Agent triage HTTP routes (/api/v1/triage)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.agents.planner.service import PlannerService
from app.api.dependencies import get_planner_service
from app.models.schemas import TriageGenerateRequest, TriagePlanRecord

router = APIRouter(prefix="/api/v1/triage", tags=["triage"])


@router.post(
    "/{event_id}/generate",
    response_model=TriagePlanRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Generate an explainable FAISS SOP-backed triage plan (PENDING_VERIFICATION)",
)
async def generate_triage_plan(
    event_id: str,
    service: Annotated[PlannerService, Depends(get_planner_service)],
    payload: TriageGenerateRequest | None = None,
) -> TriagePlanRecord:
    """Run Planner Agent local FAISS retrieval and persist a PENDING_VERIFICATION triage plan."""
    return await service.generate_triage(event_id, payload)
