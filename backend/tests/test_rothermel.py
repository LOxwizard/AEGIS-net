"""Deterministic physics sanity and monotonicity tests for Rothermel (1972) ROS."""

from __future__ import annotations

import pytest

from app.agents.simulator.rothermel import compute_rothermel_spread
from app.models.schemas import Coordinates, WildfireTelemetry, WindVector


def _telemetry(
    *,
    fuel_type: str = "Dry Dense Brush",
    wind_kmh: float = 28.4,
    direction_deg: float = 90.0,
    humidity_pct: float = 18.0,
    slope_deg: float = 10.0,
    radius_m: float = 400.0,
) -> WildfireTelemetry:
    return WildfireTelemetry(
        coordinates=Coordinates(lat=17.7231, lon=83.3012),
        fire_radiative_power_mw=140.0,
        perimeter_radius_m=radius_m,
        relative_humidity_pct=humidity_pct,
        wind_vector=WindVector(speed_kmh=wind_kmh, direction_deg=direction_deg),
        fuel_type=fuel_type,
        swir_signature=True,
        smoke_plume_detected=True,
        slope_deg=slope_deg,
    )


@pytest.mark.parametrize(
    ("fuel_type", "expected_min_ros", "expected_max_ros"),
    [
        ("Short Grass", 0.05, 5.0),
        ("Timber Litter", 0.01, 1.5),
        ("Dry Dense Brush", 0.1, 6.0),
    ],
)
def test_rothermel_ros_within_physical_sanity_bounds(
    fuel_type: str,
    expected_min_ros: float,
    expected_max_ros: float,
) -> None:
    result = compute_rothermel_spread(
        telemetry=_telemetry(fuel_type=fuel_type),
        delta_t_seconds=1800,
        event_id="WF-TEST-01",
    )
    assert expected_min_ros <= result.ros_m_per_s <= expected_max_ros
    assert result.projected_radius_m > 400.0
    assert result.projected_area_m2 > 0.0
    assert result.metadata.reaction_intensity_kw_m2 > 0.0


def test_rothermel_monotonicity_for_wind_slope_and_humidity() -> None:
    low_wind = compute_rothermel_spread(
        telemetry=_telemetry(wind_kmh=5.0),
        delta_t_seconds=1800,
        event_id="WF-WIND-LOW",
    )
    high_wind = compute_rothermel_spread(
        telemetry=_telemetry(wind_kmh=35.0),
        delta_t_seconds=1800,
        event_id="WF-WIND-HIGH",
    )
    assert high_wind.ros_m_per_s > low_wind.ros_m_per_s
    assert high_wind.metadata.wind_factor_phi_w > low_wind.metadata.wind_factor_phi_w

    flat = compute_rothermel_spread(
        telemetry=_telemetry(slope_deg=0.0),
        delta_t_seconds=1800,
        event_id="WF-FLAT",
    )
    steep = compute_rothermel_spread(
        telemetry=_telemetry(slope_deg=25.0),
        delta_t_seconds=1800,
        event_id="WF-STEEP",
    )
    assert steep.ros_m_per_s > flat.ros_m_per_s
    assert steep.metadata.slope_factor_phi_s > flat.metadata.slope_factor_phi_s

    dry = compute_rothermel_spread(
        telemetry=_telemetry(humidity_pct=12.0),
        delta_t_seconds=1800,
        event_id="WF-DRY",
    )
    humid = compute_rothermel_spread(
        telemetry=_telemetry(humidity_pct=65.0),
        delta_t_seconds=1800,
        event_id="WF-HUMID",
    )
    assert dry.ros_m_per_s > humid.ros_m_per_s


def test_predicted_geojson_is_valid_closed_polygon_biased_downwind() -> None:
    # Wind blowing due East (90 deg) should shift polygon centroid East of origin longitude.
    origin_lon = 83.3012
    result = compute_rothermel_spread(
        telemetry=_telemetry(wind_kmh=30.0, direction_deg=90.0),
        delta_t_seconds=1800,
        event_id="WF-GEO-01",
    )
    ring = result.predicted_geojson.geometry.coordinates[0]
    assert len(ring) >= 5
    assert ring[0] == ring[-1]  # Closed RFC 7946 ring
    mean_lon = sum(pt[0] for pt in ring[:-1]) / (len(ring) - 1)
    assert mean_lon > origin_lon
