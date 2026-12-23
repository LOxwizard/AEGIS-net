"""Deterministic tests for multi-modal ingestion and false-positive wildfire screening."""

from __future__ import annotations

import httpx

from app.ingestion.normalizer import normalize_fuel_type
from app.ingestion.screening import FRP_CONFIRMED_THRESHOLD_MW, screen_wildfire_telemetry
from app.models.schemas import Coordinates, ScreeningStatus, WildfireTelemetry, WindVector


def _make_telemetry(**overrides: object) -> WildfireTelemetry:
    base: dict[str, object] = {
        "coordinates": Coordinates(lat=17.7231, lon=83.3012),
        "fire_radiative_power_mw": 142.5,
        "perimeter_radius_m": 450.0,
        "relative_humidity_pct": 18.0,
        "wind_vector": WindVector(speed_kmh=28.4, direction_deg=215.0),
        "fuel_type": "Dry Dense Brush",
        "swir_signature": True,
        "smoke_plume_detected": True,
        "slope_deg": 10.0,
        "is_known_industrial_source": False,
    }
    base.update(overrides)
    return WildfireTelemetry.model_validate(base)


def test_confirmed_wildfire_requires_all_colocated_signals() -> None:
    decision = screen_wildfire_telemetry(_make_telemetry())
    assert decision.status == ScreeningStatus.CONFIRMED_WILDFIRE
    assert "142.5 MW" in decision.reason


def test_boundary_frp_at_threshold_is_filtered() -> None:
    decision = screen_wildfire_telemetry(
        _make_telemetry(fire_radiative_power_mw=FRP_CONFIRMED_THRESHOLD_MW)
    )
    assert decision.status == ScreeningStatus.FILTERED_FALSE_POSITIVE
    assert "<= 10.0 MW" in decision.reason


def test_solar_glare_zero_frp_is_filtered() -> None:
    decision = screen_wildfire_telemetry(
        _make_telemetry(
            fire_radiative_power_mw=0.0,
            swir_signature=False,
            smoke_plume_detected=False,
        )
    )
    assert decision.status == ScreeningStatus.FILTERED_FALSE_POSITIVE
    assert "solar glare" in decision.reason.lower()


def test_static_industrial_heat_source_is_filtered() -> None:
    decision = screen_wildfire_telemetry(
        _make_telemetry(
            fire_radiative_power_mw=45.0,
            swir_signature=True,
            smoke_plume_detected=True,
            is_known_industrial_source=True,
        )
    )
    assert decision.status == ScreeningStatus.FILTERED_FALSE_POSITIVE
    assert "industrial" in decision.reason.lower()


def test_missing_smoke_plume_is_filtered() -> None:
    decision = screen_wildfire_telemetry(_make_telemetry(smoke_plume_detected=False))
    assert decision.status == ScreeningStatus.FILTERED_FALSE_POSITIVE
    assert "smoke plume" in decision.reason.lower()


def test_fuel_type_normalization() -> None:
    assert normalize_fuel_type("  dry   dense brush ") == "Dry Dense Brush"
    assert normalize_fuel_type("short grass") == "Short Grass"
    assert normalize_fuel_type("timber litter") == "Timber Litter"


async def test_offline_replay_scenarios_ingest_with_provenance(
    client: httpx.AsyncClient,
) -> None:
    confirmed = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "WF-2026-VIAG-009"},
    )
    assert confirmed.status_code == 201
    confirmed_body = confirmed.json()
    assert confirmed_body["event_id"] == "WF-2026-VIAG-009"
    assert confirmed_body["screening_status"] == "CONFIRMED_WILDFIRE"
    assert confirmed_body["data_freshness"] == "simulated_replay"
    assert len(confirmed_body["source_metadata"]) == 4

    glare = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "FP-2026-SOLAR-GLARE-001"},
    )
    assert glare.status_code == 201
    assert glare.json()["screening_status"] == "FILTERED_FALSE_POSITIVE"

    industrial = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "FP-2026-INDUSTRIAL-001"},
    )
    assert industrial.status_code == 201
    assert industrial.json()["screening_status"] == "FILTERED_FALSE_POSITIVE"
