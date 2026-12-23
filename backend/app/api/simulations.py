"""Simulator Agent HTTP routes (/api/v1/simulations)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.agents.simulator.service import SimulatorService
from app.api.dependencies import get_simulator_service
from app.models.schemas import (
    SimulationCompareRequest,
    SimulationCompareResponse,
    SimulationRecord,
    SimulationRunRequest,
)

router = APIRouter(prefix="/api/v1/simulations", tags=["simulations"])


@router.post(
    "/run",
    response_model=SimulationRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Run Rothermel ROS and U-Net/YOLOv8 simulation for a confirmed wildfire incident",
)
async def run_simulation(
    payload: SimulationRunRequest,
    service: Annotated[SimulatorService, Depends(get_simulator_service)],
) -> SimulationRecord:
    """Execute physics-informed fire spread simulation and vision analysis."""
    return await service.run_simulation(payload)


@router.post(
    "/{sim_id}/compare",
    response_model=SimulationCompareResponse,
    summary="Evaluate delta-T observed perimeter Obs1 against predicted Sim1",
)
async def compare_simulation(
    sim_id: str,
    payload: SimulationCompareRequest,
    service: Annotated[SimulatorService, Depends(get_simulator_service)],
) -> SimulationCompareResponse:
    """Run bidirectional delta-T perimeter comparison and trigger re-simulation if underestimated."""
    return await service.compare_observation(sim_id, payload)
