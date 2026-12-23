"""Responder Agent dynamic pathfinding routes (/api/v1/routes)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.agents.responder.service import ResponderService
from app.api.dependencies import get_responder_service
from app.models.schemas import RouteComputeRequest, RouteRecord

router = APIRouter(prefix="/api/v1/routes", tags=["routes"])


@router.post(
    "/compute",
    response_model=RouteRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Compute A* or Dijkstra responder route with dynamic fire-perimeter penalties",
)
async def compute_responder_route(
    payload: RouteComputeRequest,
    service: Annotated[ResponderService, Depends(get_responder_service)],
) -> RouteRecord:
    """Calculate and persist a safe responder route avoiding active/predicted fire zones."""
    return await service.compute_route(payload)
