"""FastAPI dependency providers backed by app.state for clean test isolation."""

from __future__ import annotations

from fastapi import Request

from app.agents.broadcaster.service import BroadcasterService
from app.agents.planner.faiss_store import LocalFAISSSOPStore
from app.agents.planner.governance import GovernanceService
from app.agents.planner.service import PlannerService
from app.agents.responder.service import ResponderService
from app.agents.simulator.service import SimulatorService
from app.core.config import Settings
from app.core.database import DatabaseManager
from app.core.events import IncidentEventBus
from app.ingestion.service import IngestionService
from app.models.repositories import (
    ApprovalAuditRepository,
    BroadcastRepository,
    IncidentRepository,
    RouteRepository,
    SimulationRepository,
    TriageRepository,
)


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to the FastAPI application instance."""
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    """Return initialized DatabaseManager attached to the FastAPI application instance."""
    return request.app.state.db


def get_event_bus(request: Request) -> IncidentEventBus:
    """Return in-process IncidentEventBus attached to the FastAPI application instance."""
    return request.app.state.event_bus


def get_sop_store(request: Request) -> LocalFAISSSOPStore:
    """Return local FAISS SOP vector store attached to the application instance."""
    return request.app.state.sop_store


def get_incident_repo(request: Request) -> IncidentRepository:
    """Return IncidentRepository bound to the app's DatabaseManager."""
    return IncidentRepository(get_db_manager(request))


def get_simulation_repo(request: Request) -> SimulationRepository:
    """Return SimulationRepository bound to the app's DatabaseManager."""
    return SimulationRepository(get_db_manager(request))


def get_triage_repo(request: Request) -> TriageRepository:
    """Return TriageRepository bound to the app's DatabaseManager."""
    return TriageRepository(get_db_manager(request))


def get_audit_repo(request: Request) -> ApprovalAuditRepository:
    """Return ApprovalAuditRepository bound to the app's DatabaseManager."""
    return ApprovalAuditRepository(get_db_manager(request))


def get_broadcast_repo(request: Request) -> BroadcastRepository:
    """Return BroadcastRepository bound to the app's DatabaseManager."""
    return BroadcastRepository(get_db_manager(request))


def get_route_repo(request: Request) -> RouteRepository:
    """Return RouteRepository bound to the app's DatabaseManager."""
    return RouteRepository(get_db_manager(request))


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


def get_planner_service(request: Request) -> PlannerService:
    """Return PlannerService for offline FAISS SOP RAG triage generation."""
    return PlannerService(
        incident_repo=get_incident_repo(request),
        simulation_repo=get_simulation_repo(request),
        triage_repo=get_triage_repo(request),
        sop_store=get_sop_store(request),
        event_bus=get_event_bus(request),
        settings=get_app_settings(request),
    )


def get_governance_service(request: Request) -> GovernanceService:
    """Return GovernanceService enforcing Incident Commander review transitions."""
    return GovernanceService(
        triage_repo=get_triage_repo(request),
        audit_repo=get_audit_repo(request),
        planner_service=get_planner_service(request),
        event_bus=get_event_bus(request),
    )


def get_broadcaster_service(request: Request) -> BroadcasterService:
    """Return BroadcasterService enforcing hard approval guard and retry recovery."""
    return BroadcasterService(
        incident_repo=get_incident_repo(request),
        simulation_repo=get_simulation_repo(request),
        triage_repo=get_triage_repo(request),
        audit_repo=get_audit_repo(request),
        broadcast_repo=get_broadcast_repo(request),
        event_bus=get_event_bus(request),
    )


def get_responder_service(request: Request) -> ResponderService:
    """Return ResponderService computing A* / Dijkstra dynamic fire-avoidance routes."""
    return ResponderService(
        incident_repo=get_incident_repo(request),
        simulation_repo=get_simulation_repo(request),
        route_repo=get_route_repo(request),
        settings=get_app_settings(request),
        event_bus=get_event_bus(request),
    )
