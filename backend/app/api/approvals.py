"""Incident Commander governance approval routes (/api/v1/approvals)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.agents.planner.governance import GovernanceService
from app.api.dependencies import get_governance_service
from app.models.schemas import ApprovalRequest, ApprovalResponse

router = APIRouter(prefix="/api/v1/approvals", tags=["approvals"])


@router.post(
    "/{plan_id}",
    response_model=ApprovalResponse,
    summary="Submit Incident Commander APPROVE, MODIFY, or REJECT decision",
)
async def review_triage_plan(
    plan_id: str,
    payload: ApprovalRequest,
    service: Annotated[GovernanceService, Depends(get_governance_service)],
) -> ApprovalResponse:
    """Enforce governance state transitions, persist audit trail, and trigger revisions on reject."""
    return await service.review_plan(plan_id, payload)
