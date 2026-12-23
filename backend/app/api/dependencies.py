"""FastAPI dependency providers backed by app.state for clean test isolation."""

from __future__ import annotations

from fastapi import Request

from app.agents.simulator.service import SimulatorService
from app.core.config import Settings
from app.core.database import DatabaseManager
from app.ingestion.service import IngestionService
from app.models.repositories import IncidentRepository, SimulationRepository


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to the FastAPI application instance."""
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return initialized DatabaseManager attached to the FastAPI application instance."""
    return request.app.state.db


def get_incident_repo(request: Request) -> IncidentRepository:
    """Return IncidentRepository bound to the app's DatabaseManager."""
    return IncidentRepository(get_db_manager(request))


def get_simulation_repo(request: Request) -> SimulationRepository:
    """Return SimulationRepository bound to the app's DatabaseManager."""
    return SimulationRepository(get_db_manager(request))


def get_ingestion_service(request: Request) -> IngestionService:
    """Return IngestionService for telemetry intake endpoints."""
    return IngestionService(
        incident_repo=get_incident_repo(request),
        settings=get_app_settings(request),
    )


def get_simulator_service(request: Request) -> SimulatorService:
    """Return SimulatorService for fire-spread simulation and delta-T endpoints."""
    return SimulatorService(
        incident_repo=get_incident_repo(request),
        simulation_repo=get_simulation_repo(request),
        settings=get_app_settings(request),
    )
