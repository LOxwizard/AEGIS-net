"""Responder Agent routing orchestration service."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.agents.responder.router import RoadGraphRouter
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.core.events import IncidentEventBus
from app.core.logging import log_stage
from app.models.repositories import IncidentRepository, RouteRepository, SimulationRepository
from app.models.schemas import GeoJSONPolygonFeature, RouteComputeRequest, RouteRecord


class ResponderService:
    """Computes and persists dynamic fire-avoidance responder routes."""

    def __init__(
        self,
        *,
        incident_repo: IncidentRepository,
        simulation_repo: SimulationRepository,
        route_repo: RouteRepository,
        settings: Settings,
        event_bus: IncidentEventBus | None = None,
    ) -> None:
        self._incident_repo = incident_repo
        self._simulation_repo = simulation_repo
        self._route_repo = route_repo
        self._router = RoadGraphRouter(
            settings.resolved_path(settings.samples_dir) / "road_graph.json"
        )
        self._event_bus = event_bus

    async def compute_route(self, request: RouteComputeRequest) -> RouteRecord:
        """Compute an A* or Dijkstra route avoiding active and predicted fire perimeters."""
        incident = await self._incident_repo.get(request.event_id)
        if incident is None:
            raise NotFoundError(
                f"Incident '{request.event_id}' not found.",
                code="INCIDENT_NOT_FOUND",
                details={"event_id": request.event_id},
            )

        simulations = await self._simulation_repo.list_for_event(request.event_id)
        fire_polygons: list[GeoJSONPolygonFeature] = []
        if simulations:
            latest = simulations[-1]
            fire_polygons.append(latest.predicted_geojson)
            if latest.observed_geojson is not None:
                fire_polygons.append(latest.observed_geojson)

        result = self._router.compute_route(
            event_id=request.event_id,
            fire_polygons=fire_polygons,
            algorithm=request.algorithm,
            origin_node=request.origin_node,
            destination_node=request.destination_node,
            origin_coords=request.origin,
            destination_coords=request.destination,
            safety_buffer_m=request.safety_buffer_m,
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        route_id = f"RTE-{request.event_id}-{uuid.uuid4().hex[:6].upper()}"
        record = RouteRecord(
            route_id=route_id,
            event_id=request.event_id,
            algorithm=request.algorithm,
            origin_node=result.origin_node,
            destination_node=result.destination_node,
            origin=result.origin,
            destination=result.destination,
            path_nodes=result.path_nodes,
            path_geojson=result.path_geojson,
            total_distance_m=result.total_distance_m,
            total_cost=result.total_cost,
            avoided_zones_count=result.avoided_zones_count,
            computation_ms=result.computation_ms,
            created_at=now_iso,
        )
        await self._route_repo.create(record)

        log_stage(
            event_id=request.event_id,
            stage="responder_routing",
            elapsed_ms=result.computation_ms,
            route_id=route_id,
            algorithm=request.algorithm.value,
            avoided_zones_count=result.avoided_zones_count,
        )
        if self._event_bus is not None:
            await self._event_bus.publish(
                event_type="route_computed",
                event_id=request.event_id,
                payload={
                    "route_id": route_id,
                    "algorithm": request.algorithm.value,
                    "path_nodes": result.path_nodes,
                    "avoided_zones_count": result.avoided_zones_count,
                },
            )
        return record
