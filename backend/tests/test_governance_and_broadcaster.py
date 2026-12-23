"""Domain-safety tests for IC Governance Gate, Broadcaster dispatch guard, and retry buffer."""

from __future__ import annotations

import httpx


async def _prepare_pending_plan(client: httpx.AsyncClient, scenario_id: str) -> str:
    ingest = await client.post("/api/v1/telemetry/ingest", json={"scenario_id": scenario_id})
    assert ingest.status_code == 201
    event_id = ingest.json()["event_id"]

    sim = await client.post(
        "/api/v1/simulations/run",
        json={"event_id": event_id, "delta_t_seconds": 1800},
    )
    assert sim.status_code == 201

    triage = await client.post(f"/api/v1/triage/{event_id}/generate")
    assert triage.status_code == 201
    return triage.json()["plan_id"]


async def test_broadcaster_blocks_unapproved_and_rejected_plans(client: httpx.AsyncClient) -> None:
    plan_id = await _prepare_pending_plan(client, "WF-2026-VIAG-009")

    # 1. Hard guard must reject dispatch while PENDING_VERIFICATION
    blocked = await client.post(f"/api/v1/broadcasts/{plan_id}/dispatch")
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "APPROVAL_REQUIRED"

    # 2. Rejecting without comments must fail with 400
    bad_reject = await client.post(
        f"/api/v1/approvals/{plan_id}",
        json={"actor_id": "IC-HEMANTH-01", "action": "REJECT", "comments": "   "},
    )
    assert bad_reject.status_code == 400
    assert bad_reject.json()["error"]["code"] == "COMMENTS_REQUIRED_FOR_REJECT"

    # 3. Valid REJECT transitions plan to REVISION_REQUIRED and generates a new revision
    reject = await client.post(
        f"/api/v1/approvals/{plan_id}",
        json={
            "actor_id": "IC-HEMANTH-01",
            "action": "REJECT",
            "comments": "Expand downwind evacuation zone to 4.0 km due to ridge winds.",
        },
    )
    assert reject.status_code == 200
    reject_body = reject.json()
    assert reject_body["plan"]["triage_decision"]["human_approval_status"] == "REVISION_REQUIRED"
    assert reject_body["revised_plan"] is not None
    assert reject_body["revised_plan"]["revision_number"] == 2
    assert (
        reject_body["revised_plan"]["triage_decision"]["human_approval_status"]
        == "PENDING_VERIFICATION"
    )

    # 4. Hard guard must still block dispatch on the REVISION_REQUIRED plan
    blocked_rev = await client.post(f"/api/v1/broadcasts/{plan_id}/dispatch")
    assert blocked_rev.status_code == 409
    assert blocked_rev.json()["error"]["code"] == "APPROVAL_REQUIRED"

    # 5. Double-reviewing an already transitioned plan fails with 409
    double_review = await client.post(
        f"/api/v1/approvals/{plan_id}",
        json={"actor_id": "IC-HEMANTH-01", "action": "APPROVE", "comments": "Late approve"},
    )
    assert double_review.status_code == 409
    assert double_review.json()["error"]["code"] == "INVALID_STATE_TRANSITION"


async def test_modify_approval_four_channels_and_retry_buffer_flush(
    client: httpx.AsyncClient,
) -> None:
    plan_id = await _prepare_pending_plan(client, "WF-2026-VIAG-009")

    modify = await client.post(
        f"/api/v1/approvals/{plan_id}",
        json={
            "actor_id": "IC-HEMANTH-01",
            "action": "MODIFY",
            "comments": "Verified perimeter; prioritize east corridor evacuation.",
            "modified_actions": [
                "Activate Civil Siren Sector 09",
                "Issue WEA 3.5 km downwind alert",
            ],
        },
    )
    assert modify.status_code == 200
    mod_body = modify.json()
    assert mod_body["plan"]["triage_decision"]["human_approval_status"] == (
        "APPROVED_WITH_MODIFICATIONS"
    )
    assert mod_body["audit"]["modifications"] is not None

    # Dispatch with simulated transient outage on two channels
    dispatch = await client.post(
        f"/api/v1/broadcasts/{plan_id}/dispatch",
        json={"simulate_transient_failure_channels": ["civil_siren", "eas_cap"]},
    )
    assert dispatch.status_code == 201
    disp_body = dispatch.json()
    channels = disp_body["channels"]
    assert channels["civil_siren"]["state"] is True
    assert "SIMULATION" in channels["civil_siren"]["simulation_notice"]
    assert channels["wea_mobile"]["radius_km"] == 3.0
    assert channels["eas_cap"]["urgency"] == "Immediate"
    assert channels["tactical_json"]["geojson"]["geometry"]["type"] == "Polygon"

    statuses = {d["channel"]: d["status"] for d in disp_body["deliveries"]}
    assert statuses["civil_siren"] == "retrying"
    assert statuses["eas_cap"] == "retrying"
    assert statuses["wea_mobile"] == "delivered"
    assert statuses["tactical_json"] == "delivered"

    # Flush retry buffer -> 100% delivery recovery
    flush = await client.post("/api/v1/broadcasts/retry-flush")
    assert flush.status_code == 200
    flush_body = flush.json()
    assert flush_body["flushed_count"] == 2
    assert flush_body["delivered_count"] == 2
    assert flush_body["remaining_pending"] == 0
    assert all(d["status"] == "delivered" and d["attempts"] == 2 for d in flush_body["deliveries"])
