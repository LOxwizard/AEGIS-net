"""Tests for idempotent /api/v1/sync/batch, WS /ws/incidents, and <4s full pipeline latency."""

from __future__ import annotations

import time

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


async def test_edge_sync_batch_idempotency_and_conflict_reporting(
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
    triage = await client.post("/api/v1/triage/WF-2026-VIAG-009/generate")
    assert triage.status_code == 201
    plan_id = triage.json()["plan_id"]

    # Send a FIFO batch containing:
    # 1. Valid APPROVE (client_action_id = ACT-001) -> synced
    # 2. Duplicate retry of ACT-001 -> duplicate_ignored
    # 3. Conflicting second action (ACT-002) on the already-APPROVED plan -> conflict (409)
    sync_res = await client.post(
        "/api/v1/sync/batch",
        json={
            "actions": [
                {
                    "client_action_id": "ACT-001",
                    "action_type": "APPROVE",
                    "plan_id": plan_id,
                    "actor_id": "IC-OFFLINE-01",
                    "comments": "Approved offline during outage.",
                },
                {
                    "client_action_id": "ACT-001",
                    "action_type": "APPROVE",
                    "plan_id": plan_id,
                    "actor_id": "IC-OFFLINE-01",
                    "comments": "Duplicate retry after reconnect.",
                },
                {
                    "client_action_id": "ACT-002",
                    "action_type": "REJECT",
                    "plan_id": plan_id,
                    "actor_id": "IC-OFFLINE-02",
                    "comments": "Conflicting stale override.",
                },
            ]
        },
    )
    assert sync_res.status_code == 200
    body = sync_res.json()
    assert body["processed_count"] == 3
    assert body["synced_count"] == 1
    assert body["duplicate_count"] == 1
    assert body["conflict_count"] == 1
    assert body["results"][0]["status"] == "synced"
    assert body["results"][1]["status"] == "duplicate_ignored"
    assert body["results"][2]["status"] == "conflict"
    assert body["results"][2]["http_status"] == 409


def test_websocket_incidents_stream_and_full_pipeline_under_4s(
    test_settings: Settings,
) -> None:
    application = create_app(test_settings)
    with TestClient(application) as sync_client:
        started = time.perf_counter()

        with sync_client.websocket_connect("/ws/incidents") as ws:
            welcome = ws.receive_json()
            assert welcome["event_type"] == "connected"

            # Execute full Phase 1-5 operational loop
            r_ingest = sync_client.post(
                "/api/v1/telemetry/ingest",
                json={"scenario_id": "WF-2026-VIAG-009"},
            )
            assert r_ingest.status_code == 201

            r_sim = sync_client.post(
                "/api/v1/simulations/run",
                json={"event_id": "WF-2026-VIAG-009", "delta_t_seconds": 1800},
            )
            assert r_sim.status_code == 201

            r_triage = sync_client.post("/api/v1/triage/WF-2026-VIAG-009/generate")
            assert r_triage.status_code == 201
            plan_id = r_triage.json()["plan_id"]
            ev_triage = ws.receive_json()
            assert ev_triage["event_type"] == "triage_generated"
            assert ev_triage["payload"]["plan_id"] == plan_id

            r_approve = sync_client.post(
                f"/api/v1/approvals/{plan_id}",
                json={
                    "actor_id": "IC-HEMANTH-01",
                    "action": "APPROVE",
                    "comments": "Verified live drill.",
                },
            )
            assert r_approve.status_code == 200
            ev_approve = ws.receive_json()
            assert ev_approve["event_type"] == "plan_approved"

            r_broadcast = sync_client.post(f"/api/v1/broadcasts/{plan_id}/dispatch")
            assert r_broadcast.status_code == 201
            ev_broadcast = ws.receive_json()
            assert ev_broadcast["event_type"] == "broadcast_dispatched"

            r_route = sync_client.post(
                "/api/v1/routes/compute",
                json={"event_id": "WF-2026-VIAG-009", "algorithm": "astar"},
            )
            assert r_route.status_code == 201
            ev_route = ws.receive_json()
            assert ev_route["event_type"] == "route_computed"

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        assert elapsed_ms < 4000.0, f"Full Phase 1-5 loop exceeded <4s NFR: {elapsed_ms:.1f}ms"
