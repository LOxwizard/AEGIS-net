"""Tests for non-overlapping U-Net/YOLOv8 adapters and delta-T comparison branching."""

from __future__ import annotations

import math

from app.agents.simulator.feedback import (
    estimate_polygon_area_and_radius_m,
    evaluate_delta_t_comparison,
)
from app.agents.simulator.rothermel import build_elliptical_perimeter_geojson
from app.agents.simulator.vision import run_vision_pipeline
from app.core.config import Settings
from app.models.schemas import (
    ComparisonStatus,
    Coordinates,
    ThreatLevel,
    WildfireTelemetry,
    WindVector,
)


def test_vision_pipeline_non_overlapping_contracts() -> None:
    telemetry = WildfireTelemetry(
        coordinates=Coordinates(lat=17.7231, lon=83.3012),
        fire_radiative_power_mw=142.5,
        perimeter_radius_m=450.0,
        relative_humidity_pct=18.0,
        wind_vector=WindVector(speed_kmh=28.4, direction_deg=215.0),
        fuel_type="Dry Dense Brush",
        swir_signature=True,
        smoke_plume_detected=True,
    )
    summary = run_vision_pipeline(
        event_id="WF-VISION-01",
        telemetry=telemetry,
        ros_m_per_s=1.1,
        settings=Settings(),
    )

    assert summary.unet.mode == "deterministic_fallback"
    assert set(summary.unet.class_ratios.keys()) == {
        "Vegetation",
        "Active Flame",
        "Smoke",
        "Burn Scar",
    }
    assert math.isclose(sum(summary.unet.class_ratios.values()), 1.0, abs_tol=1e-3)
    assert summary.unet.observed_radius_m == 450.0

    assert summary.yolo.mode == "deterministic_fallback"
    labels = {det.label for det in summary.yolo.detections}
    assert {"thermal_hotspot", "flame_plume", "smoke_column"}.issubset(labels)
    assert summary.yolo.threat_level == ThreatLevel.LEVEL_3_CRITICAL


def test_delta_t_comparison_on_track_vs_critical_underestimated() -> None:
    on_track = evaluate_delta_t_comparison(
        predicted_radius_m=1000.0,
        predicted_area_m2=math.pi * (1000.0**2),
        observed_radius_m=950.0,
        observed_area_m2=math.pi * (950.0**2),
    )
    assert on_track.comparison_status == ComparisonStatus.ON_TRACK
    assert on_track.model_on_track is True
    assert on_track.critical_acceleration is False
    assert on_track.re_simulate is False
    assert on_track.overshoot_ratio < 1.0

    underestimated = evaluate_delta_t_comparison(
        predicted_radius_m=1000.0,
        predicted_area_m2=math.pi * (1000.0**2),
        observed_radius_m=1350.0,
        observed_area_m2=math.pi * (1350.0**2),
    )
    assert underestimated.comparison_status == ComparisonStatus.CRITICAL_UNDERESTIMATED
    assert underestimated.model_on_track is False
    assert underestimated.critical_acceleration is True
    assert underestimated.re_simulate is True
    assert underestimated.overshoot_ratio > 1.0


def test_polygon_area_and_radius_estimation_accuracy() -> None:
    circle = build_elliptical_perimeter_geojson(
        center_lat=17.7231,
        center_lon=83.3012,
        semi_major_m=500.0,
        semi_minor_m=500.0,
        downwind_shift_m=0.0,
        direction_deg=0.0,
        properties={},
        num_vertices=72,
    )
    area_m2, radius_m = estimate_polygon_area_and_radius_m(circle)
    assert math.isclose(radius_m, 500.0, rel_tol=0.02)
    assert math.isclose(area_m2, math.pi * (500.0**2), rel_tol=0.04)
