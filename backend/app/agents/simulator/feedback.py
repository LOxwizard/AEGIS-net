"""Bidirectional delta-T observed vs. predicted perimeter comparison loop.

Domain-Safety Critical Module (KB-APP-002 Rule 3 & KB-BE-001 Section 3):
- Case A (Obs1 <= Sim1): ON_TRACK (model_on_track=True, re_simulate=False)
- Case B (Obs1 > Sim1):  CRITICAL_UNDERESTIMATED (critical_acceleration=True,
  re_simulate=True, updates baseline to Obs1 and triggers re-simulation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.models.schemas import ComparisonStatus, GeoJSONPolygonFeature


@dataclass(frozen=True)
class DeltaTComparisonEvaluation:
    """Deterministic evaluation of observed boundary Obs1 against predicted Sim1."""

    comparison_status: ComparisonStatus
    model_on_track: bool
    critical_acceleration: bool
    re_simulate: bool
    predicted_radius_m: float
    observed_radius_m: float
    predicted_area_m2: float
    observed_area_m2: float
    radius_delta_m: float
    overshoot_ratio: float
    recommended_next_action: str


def estimate_polygon_area_and_radius_m(feature: GeoJSONPolygonFeature) -> tuple[float, float]:
    """Compute approximate planar area (m^2) and equivalent radius (m) of a GeoJSON Polygon."""
    rings = feature.geometry.coordinates
    if not rings or len(rings[0]) < 4:
        raise ValueError("GeoJSON Polygon exterior ring must contain at least 4 coordinates.")

    ring = rings[0]
    mean_lat = sum(point[1] for point in ring[:-1]) / max(1, len(ring) - 1)
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * max(0.05, math.cos(math.radians(mean_lat)))

    # Shoelace formula in local metric tangent plane
    area_sum = 0.0
    for idx in range(len(ring) - 1):
        x1 = ring[idx][0] * meters_per_deg_lon
        y1 = ring[idx][1] * meters_per_deg_lat
        x2 = ring[idx + 1][0] * meters_per_deg_lon
        y2 = ring[idx + 1][1] * meters_per_deg_lat
        area_sum += x1 * y2 - x2 * y1

    area_m2 = max(1.0, abs(area_sum) * 0.5)
    equivalent_radius_m = math.sqrt(area_m2 / math.pi)
    return round(area_m2, 2), round(equivalent_radius_m, 2)


def evaluate_delta_t_comparison(
    *,
    predicted_radius_m: float,
    predicted_area_m2: float,
    observed_radius_m: float,
    observed_area_m2: float,
) -> DeltaTComparisonEvaluation:
    """Compare observed perimeter Obs1 against Rothermel predicted Sim1."""
    radius_delta_m = round(observed_radius_m - predicted_radius_m, 2)
    radius_ratio = observed_radius_m / predicted_radius_m if predicted_radius_m > 0 else 1.0
    area_ratio = observed_area_m2 / predicted_area_m2 if predicted_area_m2 > 0 else 1.0
    overshoot_ratio = round(max(radius_ratio, area_ratio), 4)

    # Strictly follow Rule 3: Obs1 <= Sim1 -> ON_TRACK; Obs1 > Sim1 -> CRITICAL_UNDERESTIMATED
    if observed_radius_m <= predicted_radius_m and observed_area_m2 <= predicted_area_m2:
        return DeltaTComparisonEvaluation(
            comparison_status=ComparisonStatus.ON_TRACK,
            model_on_track=True,
            critical_acceleration=False,
            re_simulate=False,
            predicted_radius_m=round(predicted_radius_m, 2),
            observed_radius_m=round(observed_radius_m, 2),
            predicted_area_m2=round(predicted_area_m2, 2),
            observed_area_m2=round(observed_area_m2, 2),
            radius_delta_m=radius_delta_m,
            overshoot_ratio=overshoot_ratio,
            recommended_next_action="RETAIN_CURRENT_PLAN",
        )

    return DeltaTComparisonEvaluation(
        comparison_status=ComparisonStatus.CRITICAL_UNDERESTIMATED,
        model_on_track=False,
        critical_acceleration=True,
        re_simulate=True,
        predicted_radius_m=round(predicted_radius_m, 2),
        observed_radius_m=round(observed_radius_m, 2),
        predicted_area_m2=round(predicted_area_m2, 2),
        observed_area_m2=round(observed_area_m2, 2),
        radius_delta_m=radius_delta_m,
        overshoot_ratio=overshoot_ratio,
        recommended_next_action="RE_SIMULATE_AND_TRIGGER_PLANNER_REASSESSMENT",
    )
