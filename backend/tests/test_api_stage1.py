"""End-to-end Stage 1 API pipeline tests including latency (< 4000 ms) assertion."""

from __future__ import annotations

import time

import httpx


async def test_stage1_end_to_end_pipeline_and_latency(client: httpx.AsyncClient) -> None:
    started = time.perf_counter()

    # 1. Ingest confirmed wildfire scenario
    ingest_res = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "WF-2026-VIAG-009"},
    )
    assert ingest_res.status_code == 201
    incident = ingest_res.json()
    event_id = incident["event_id"]
    assert incident["screening_status"] == "CONFIRMED_WILDFIRE"

    # 2. Run Simulator Agent (Rothermel + U-Net + YOLOv8)
    sim_res = await client.post(
        "/api/v1/simulations/run",
        json={"event_id": event_id, "delta_t_seconds": 1800},
    )
    assert sim_res.status_code == 201
    sim = sim_res.json()
    sim_id = sim["sim_id"]
    assert sim["ros_m_per_s"] > 0.0
    assert sim["projected_radius_m"] > 450.0
    assert sim["comparison_status"] == "PENDING"

    # 3. Compare Obs1 <= Sim1 (ON_TRACK)
    on_track_res = await client.post(
        f"/api/v1/simulations/{sim_id}/compare",
        json={"observed_scenario_id": "OBS-VIAG-009-ON-TRACK"},
    )
    assert on_track_res.status_code == 200
    on_track = on_track_res.json()
    assert on_track["comparison_status"] == "ON_TRACK"
    assert on_track["re_simulate"] is False
    assert on_track["re_simulation"] is None

    # 4. Run a second simulation and compare Obs1 > Sim1 (CRITICAL_UNDERESTIMATED -> re-simulate)
    sim2_res = await client.post(
        "/api/v1/simulations/run",
        json={"event_id": event_id, "delta_t_seconds": 1800},
    )
    assert sim2_res.status_code == 201
    sim2_id = sim2_res.json()["sim_id"]

    accel_res = await client.post(
        f"/api/v1/simulations/{sim2_id}/compare",
        json={"observed_scenario_id": "OBS-VIAG-009-ACCELERATED"},
    )
    assert accel_res.status_code == 200
    accel = accel_res.json()
    assert accel["comparison_status"] == "CRITICAL_UNDERESTIMATED"
    assert accel["critical_acceleration"] is True
    assert accel["re_simulate"] is True
    assert accel["re_simulation"] is not None
    assert accel["re_simulation"]["projected_radius_m"] > accel["observed_radius_m"]

    # 5. Verify Incident List & Detail snapshots persist all simulations
    list_res = await client.get("/api/v1/incidents")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    detail_res = await client.get(f"/api/v1/incidents/{event_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["incident"]["event_id"] == event_id
    # 2 explicit simulations + 1 triggered re-simulation = 3 persisted runs
    assert len(detail["simulations"]) == 3
    assert detail["latest_simulation"]["sim_id"] == accel["re_simulation"]["sim_id"]

    total_elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert total_elapsed_ms < 4000.0, f"Stage 1 pipeline exceeded <4s NFR: {total_elapsed_ms:.1f}ms"


async def test_false_positive_incident_cannot_run_simulation(client: httpx.AsyncClient) -> None:
    ingest_res = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "FP-2026-SOLAR-GLARE-001"},
    )
    assert ingest_res.status_code == 201
    event_id = ingest_res.json()["event_id"]

    sim_res = await client.post(
        "/api/v1/simulations/run",
        json={"event_id": event_id, "delta_t_seconds": 1800},
    )
    assert sim_res.status_code == 409
    assert sim_res.json()["error"]["code"] == "FALSE_POSITIVE_INCIDENT"
