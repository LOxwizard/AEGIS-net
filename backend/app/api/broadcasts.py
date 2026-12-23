"""Broadcaster Agent alert dispatch and retry-buffer routes (/api/v1/broadcasts)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.agents.broadcaster.service import BroadcasterService
from app.api.dependencies import get_broadcaster_service
from app.models.schemas import (
    BroadcastDispatchRequest,
    BroadcastDispatchResponse,
    RetryFlushResponse,
)

router = APIRouter(prefix="/api/v1/broadcasts", tags=["broadcasts"])


@router.post(
    "/{plan_id}/dispatch",
    response_model=BroadcastDispatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Format and dispatch multi-channel alerts for an approved triage plan",
)
async def dispatch_broadcasts(
    plan_id: str,
    service: Annotated[BroadcasterService, Depends(get_broadcaster_service)],
    payload: BroadcastDispatchRequest | None = None,
) -> BroadcastDispatchResponse:
    """Enforce hard approval guard and persist 4 simulated channel deliveries."""
    return await service.dispatch(plan_id, payload)


@router.post(
    "/retry-flush",
    response_model=RetryFlushResponse,
    summary="Flush queued or retrying Broadcaster alert deliveries",
)
async def flush_broadcast_retries(
    service: Annotated[BroadcasterService, Depends(get_broadcaster_service)],
) -> RetryFlushResponse:
    """Retry all queued/retrying outbound deliveries to recover to 100% delivery."""
    return await service.flush_retry_buffer()
