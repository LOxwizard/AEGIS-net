"""Deterministic tests for Responder Agent A* and Dijkstra dynamic fire-avoidance routing."""

from __future__ import annotations

import httpx

from app.agents.responder.router import RoadGraphRouter
from app.core.config import Settings
from app.models.schemas import RouteAlgorithm


def test_clear_road_baseline_takes_direct_central_corridor() -> None:
    settings = Settings()
    router = RoadGraphRouter(settings.resolved_path(settings.samples_dir) / "road_graph.json")

    clear_astar = router.compute_route(
        event_id="WF-CLEAR",
        fire_polygons=[],
        algorithm=RouteAlgorithm.ASTAR,
    )
    clear_dijkstra = router.compute_route(
        event_id="WF-CLEAR",
        fire_polygons=[],
        algorithm=RouteAlgorithm.DIJKSTRA,
    )

    assert "CENTRAL_CROSSING" in clear_astar.path_nodes
    assert clear_astar.path_nodes == clear_dijkstra.path_nodes
    assert clear_astar.avoided_zones_count == 0


async def test_astar_and_dijkstra_reroute_around_active_fire_perimeter(
    client: httpx.AsyncClient,
) -> None:
    ingest = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "WF-2026-VIAG-009"},
    )
    assert ingest.status_code == 201

    sim = await client.post(
        "/api/v1/simulations/run",
        json={"event_id": "WF-2026-VIAG-009", "delta_t_seconds": 1800},
    )
    assert sim.status_code == 201

    astar_res = await client.post(
        "/api/v1/routes/compute",
        json={
            "event_id": "WF-2026-VIAG-009",
            "origin_node": "STATION_WEST",
            "destination_node": "SAFE_ZONE_EAST",
            "algorithm": "astar",
            "safety_buffer_m": 500.0,
        },
    )
    assert astar_res.status_code == 201
    astar = astar_res.json()

    dijkstra_res = await client.post(
        "/api/v1/routes/compute",
        json={
            "event_id": "WF-2026-VIAG-009",
            "origin_node": "STATION_WEST",
            "destination_node": "SAFE_ZONE_EAST",
            "algorithm": "dijkstra",
            "safety_buffer_m": 500.0,
        },
    )
    assert dijkstra_res.status_code == 201
    dijkstra = dijkstra_res.json()

    # Both algorithms must avoid the burning CENTRAL_CROSSING node and agree on optimal safe path
    assert "CENTRAL_CROSSING" not in astar["path_nodes"]
    assert "CENTRAL_CROSSING" not in dijkstra["path_nodes"]
    assert astar["path_nodes"] == dijkstra["path_nodes"]
    assert astar["avoided_zones_count"] >= 1
    assert astar["path_geojson"]["geometry"]["type"] == "LineString"
    assert len(astar["path_geojson"]["geometry"]["coordinates"]) == len(astar["path_nodes"])
    assert astar["total_cost"] == dijkstra["total_cost"]
