"""AEGIS-Net FastAPI application factory, lifespan hooks, and /health endpoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.agents.planner.faiss_store import LocalFAISSSOPStore
from app.agents.simulator.vision import UNetSegmentationAdapter, YOLOv8HazardAdapter
from app.api.approvals import router as approvals_router
from app.api.broadcasts import router as broadcasts_router
from app.api.incidents import router as incidents_router
from app.api.routes import router as routes_router
from app.api.simulations import router as simulations_router
from app.api.sync import router as sync_router
from app.api.telemetry import router as telemetry_router
from app.api.triage import router as triage_router
from app.api.ws import router as ws_router
from app.core.config import Settings, get_settings
from app.core.database import DatabaseManager
from app.core.errors import register_exception_handlers
from app.core.events import IncidentEventBus
from app.core.logging import configure_logging
from app.models.schemas import HealthDependencyStatus, HealthResponse


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure an AEGIS-Net FastAPI instance."""
    runtime_settings = settings or get_settings()
    configure_logging(runtime_settings.aegis_log_level)

    db_path = (
        ":memory:"
        if runtime_settings.database_path == ":memory:"
        else runtime_settings.resolved_path(runtime_settings.database_path)
    )
    db_manager = DatabaseManager(db_path)
    sop_store = LocalFAISSSOPStore(runtime_settings)
    event_bus = IncidentEventBus()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        await application.state.db.initialize()
        application.state.sop_store.ensure_loaded()
        yield

    application = FastAPI(
        title="AEGIS-Net Backend",
        version="0.1.0",
        description=(
            "Autonomous Emergency Grid & Intelligent Simulation Network (Wildfire Management Focus)"
        ),
        lifespan=lifespan,
    )

    application.state.settings = runtime_settings
    application.state.db = db_manager
    application.state.sop_store = sop_store
    application.state.event_bus = event_bus

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)
    application.include_router(telemetry_router)
    application.include_router(incidents_router)
    application.include_router(simulations_router)
    application.include_router(triage_router)
    application.include_router(approvals_router)
    application.include_router(broadcasts_router)
    application.include_router(routes_router)
    application.include_router(sync_router)
    application.include_router(ws_router)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        db: DatabaseManager = request.app.state.db
        store: LocalFAISSSOPStore = request.app.state.sop_store
        sqlite_ok = await db.ping()
        unet_mode = UNetSegmentationAdapter(cfg.unet_weights_path).runtime_mode
        yolo_mode = YOLOv8HazardAdapter(cfg.yolo_weights_path).runtime_mode

        dependencies = HealthDependencyStatus(
            sqlite="ok" if sqlite_ok else "degraded",
            celery_mode="eager_local" if cfg.celery_task_always_eager else "redis_broker",
            vision_unet_mode=unet_mode,
            vision_yolo_mode=yolo_mode,
            faiss_index_ready=store.is_ready,
        )
        return HealthResponse(
            status="ok" if sqlite_ok else "degraded",
            dependencies=dependencies,
        )

    return application


app = create_app()
