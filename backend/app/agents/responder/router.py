"""Responder Agent dynamic fire-perimeter pathfinding (A* & Dijkstra over NetworkX).

Implements KB-BE-001 Section 4:
- Weighted tactical road graph G = (V, E) with base Haversine edge lengths.
- Dynamic obstacle penalties:
  - Edges intersecting active or predicted fire perimeter polygons receive extreme
    impassable penalty (1e6).
  - Edges inside configurable safety_buffer_m (default 500 m) receive additive risk
    penalty: w_risk(e) = alpha * w_base(e) * (1 - d / d_buffer).
- Supports both A* (with admissible Haversine heuristic h(v, t)) and Dijkstra (h = 0).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from app.core.errors import NotFoundError
from app.models.schemas import (
    Coordinates,
    GeoJSONLineStringFeature,
    GeoJSONLineStringGeometry,
    GeoJSONPolygonFeature,
    RouteAlgorithm,
)

EARTH_RADIUS_M: float = 6_371_000.0
IMPASSABLE_PENALTY: float = 1_000_000.0
BUFFER_PENALTY_ALPHA: float = 5.0


@dataclass(frozen=True)
class ComputedPathResult:
    """Outputs of a single A* or Dijkstra dynamic fire-avoidance route search."""

    origin_node: str
    destination_node: str
    origin: Coordinates
    destination: Coordinates
    path_nodes: list[str]
    path_geojson: GeoJSONLineStringFeature
    total_distance_m: float
    total_cost: float
    avoided_zones_count: int
    computation_ms: float


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _project_to_meters(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * max(0.05, math.cos(math.radians(ref_lat)))
    return ((lon - ref_lon) * meters_per_deg_lon, (lat - ref_lat) * meters_per_deg_lat)


def _point_in_polygon(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for idx in range(n - 1):
        x1, y1 = poly[idx]
        x2, y2 = poly[idx + 1]
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside
    return inside


def _point_to_segment_dist(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0.0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _edge_distance_to_polygon_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    polygon: GeoJSONPolygonFeature,
) -> float:
    """Estimate minimum distance (m) from a road edge to a fire perimeter polygon (0 if inside)."""
    ring = polygon.geometry.coordinates[0]
    ref_lat = (lat1 + lat2) * 0.5
    ref_lon = (lon1 + lon2) * 0.5
    poly_xy = [_project_to_meters(pt[1], pt[0], ref_lat, ref_lon) for pt in ring]

    # Sample 5 points along the road edge (endpoints + quarter points + midpoint)
    sample_fracs = (0.0, 0.25, 0.5, 0.75, 1.0)
    min_dist = float("inf")
    for frac in sample_fracs:
        slat = lat1 + frac * (lat2 - lat1)
        slon = lon1 + frac * (lon2 - lon1)
        sx, sy = _project_to_meters(slat, slon, ref_lat, ref_lon)
        if _point_in_polygon(sx, sy, poly_xy):
            return 0.0
        for idx in range(len(poly_xy) - 1):
            x1, y1 = poly_xy[idx]
            x2, y2 = poly_xy[idx + 1]
            dist = _point_to_segment_dist(sx, sy, x1, y1, x2, y2)
            min_dist = min(min_dist, dist)
    return min_dist


class RoadGraphRouter:
    """Computes A* and Dijkstra responder paths with dynamic fire-perimeter penalties."""

    def __init__(self, road_graph_file: Path) -> None:
        self._graph_file = road_graph_file

    def _load_raw_graph(self) -> dict[str, Any]:
        if not self._graph_file.is_file():
            raise NotFoundError(
                f"Road graph file not found at {self._graph_file}.",
                code="ROAD_GRAPH_MISSING",
            )
        return json.loads(self._graph_file.read_text(encoding="utf-8"))

    def compute_route(
        self,
        *,
        event_id: str,
        fire_polygons: list[GeoJSONPolygonFeature],
        algorithm: RouteAlgorithm = RouteAlgorithm.ASTAR,
        origin_node: str | None = None,
        destination_node: str | None = None,
        origin_coords: Coordinates | None = None,
        destination_coords: Coordinates | None = None,
        safety_buffer_m: float = 500.0,
    ) -> ComputedPathResult:
        """Compute minimum risk-adjusted path avoiding active and predicted fire perimeters."""
        started = time.perf_counter()
        raw = self._load_raw_graph()
        nodes_by_id: dict[str, dict[str, Any]] = {node["id"]: node for node in raw["nodes"]}

        src_id = self._resolve_node(
            nodes_by_id=nodes_by_id,
            explicit_node=origin_node,
            coords=origin_coords,
            default_node=raw["default_origin"],
            role="origin",
        )
        dst_id = self._resolve_node(
            nodes_by_id=nodes_by_id,
            explicit_node=destination_node,
            coords=destination_coords,
            default_node=raw["default_destination"],
            role="destination",
        )

        graph = nx.Graph()
        for node_id, node in nodes_by_id.items():
            graph.add_node(node_id, lat=node["lat"], lon=node["lon"], label=node["label"])

        penalized_edges: set[tuple[str, str]] = set()
        for u, v in raw["edges"]:
            nu = nodes_by_id[u]
            nv = nodes_by_id[v]
            base_dist = haversine_m(nu["lat"], nu["lon"], nv["lat"], nv["lon"])

            penalty = 0.0
            for poly in fire_polygons:
                dist_to_fire = _edge_distance_to_polygon_m(
                    nu["lat"], nu["lon"], nv["lat"], nv["lon"], poly
                )
                if dist_to_fire <= 0.0:
                    penalty = max(penalty, IMPASSABLE_PENALTY)
                elif safety_buffer_m > 0.0 and dist_to_fire < safety_buffer_m:
                    buf_penalty = (
                        BUFFER_PENALTY_ALPHA * base_dist * (1.0 - dist_to_fire / safety_buffer_m)
                    )
                    penalty = max(penalty, buf_penalty)

            if penalty > 0.0:
                penalized_edges.add((u, v))
                penalized_edges.add((v, u))

            graph.add_edge(
                u,
                v,
                base_distance_m=base_dist,
                penalty=penalty,
                weight=base_dist + penalty,
            )

        if algorithm == RouteAlgorithm.ASTAR:

            def heuristic(node_a: str, node_b: str) -> float:
                na = graph.nodes[node_a]
                nb = graph.nodes[node_b]
                return haversine_m(na["lat"], na["lon"], nb["lat"], nb["lon"])

            path_nodes: list[str] = nx.astar_path(
                graph,
                source=src_id,
                target=dst_id,
                heuristic=heuristic,
                weight="weight",
            )
        else:
            path_nodes = nx.dijkstra_path(graph, source=src_id, target=dst_id, weight="weight")

        total_distance = 0.0
        total_cost = 0.0
        used_penalized = 0
        for idx in range(len(path_nodes) - 1):
            edge_data = graph.edges[path_nodes[idx], path_nodes[idx + 1]]
            total_distance += float(edge_data["base_distance_m"])
            total_cost += float(edge_data["weight"])
            if float(edge_data["penalty"]) > 0.0:
                used_penalized += 1

        # Unique undirected penalized road segments avoided by the computed path
        total_penalized_segments = len(penalized_edges) // 2
        avoided_count = max(0, total_penalized_segments - used_penalized)

        line_coords = [
            [round(float(graph.nodes[n]["lon"]), 6), round(float(graph.nodes[n]["lat"]), 6)]
            for n in path_nodes
        ]
        computation_ms = round((time.perf_counter() - started) * 1000.0, 2)

        feature = GeoJSONLineStringFeature(
            type="Feature",
            geometry=GeoJSONLineStringGeometry(type="LineString", coordinates=line_coords),
            properties={
                "event_id": event_id,
                "algorithm": algorithm.value,
                "path_nodes": path_nodes,
                "total_distance_m": round(total_distance, 2),
                "total_cost": round(total_cost, 2),
                "avoided_zones_count": avoided_count,
                "safety_buffer_m": safety_buffer_m,
                "computation_ms": computation_ms,
            },
        )

        return ComputedPathResult(
            origin_node=src_id,
            destination_node=dst_id,
            origin=Coordinates(lat=nodes_by_id[src_id]["lat"], lon=nodes_by_id[src_id]["lon"]),
            destination=Coordinates(lat=nodes_by_id[dst_id]["lat"], lon=nodes_by_id[dst_id]["lon"]),
            path_nodes=path_nodes,
            path_geojson=feature,
            total_distance_m=round(total_distance, 2),
            total_cost=round(total_cost, 2),
            avoided_zones_count=avoided_count,
            computation_ms=computation_ms,
        )

    @staticmethod
    def _resolve_node(
        *,
        nodes_by_id: dict[str, dict[str, Any]],
        explicit_node: str | None,
        coords: Coordinates | None,
        default_node: str,
        role: str,
    ) -> str:
        if explicit_node is not None:
            if explicit_node not in nodes_by_id:
                raise NotFoundError(
                    f"Unknown {role} node '{explicit_node}'.",
                    code="ROUTE_NODE_NOT_FOUND",
                    details={"available_nodes": sorted(nodes_by_id.keys())},
                )
            return explicit_node

        if coords is not None:
            return min(
                nodes_by_id.keys(),
                key=lambda nid: haversine_m(
                    coords.lat,
                    coords.lon,
                    nodes_by_id[nid]["lat"],
                    nodes_by_id[nid]["lon"],
                ),
            )

        return default_node
