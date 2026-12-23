"""Celery application with local eager fallback for Redis-free operation."""

from __future__ import annotations

import asyncio
from typing import Any

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "aegis_net",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)


@celery_app.task(name="aegis_net.run_simulation_task")
def run_simulation_task(event_id: str, delta_t_seconds: int = 1800) -> dict[str, Any]:
    """Celery task wrapper delegating directly to SimulatorService."""
    from app.agents.simulator.service import SimulatorService
    from app.core.database import DatabaseManager
    from app.models.repositories import IncidentRepository, SimulationRepository
    from app.models.schemas import SimulationRunRequest

    runtime_settings = get_settings()
    db = DatabaseManager(runtime_settings.resolved_path(runtime_settings.database_path))

    async def _execute() -> dict[str, Any]:
        await db.initialize()
        service = SimulatorService(
            incident_repo=IncidentRepository(db),
            simulation_repo=SimulationRepository(db),
            settings=runtime_settings,
        )
        result = await service.run_simulation(
            SimulationRunRequest(event_id=event_id, delta_t_seconds=delta_t_seconds)
        )
        return result.model_dump(mode="json")

    return asyncio.run(_execute())
