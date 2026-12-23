"""Deterministic tests for offline local FAISS SOP store and Planner Agent triage."""

from __future__ import annotations

from pathlib import Path

import httpx

from app.agents.planner.faiss_store import LocalFAISSSOPStore
from app.core.config import Settings


def test_local_faiss_store_builds_persists_and_reloads_offline(tmp_path: Path) -> None:
    settings = Settings(faiss_index_dir=str(tmp_path / "faiss_idx"))
    store = LocalFAISSSOPStore(settings)
    assert store.is_ready is False

    chunks, actions = store.query(
        "Dry Dense Brush chaparral high wind 28 km/h low humidity 18% mandatory evacuation",
        top_k=3,
    )
    assert store.is_ready is True
    assert len(chunks) == 3
    assert any(chunk.doc_id == "FEMA_NIMS_SOP_Section_4.2" for chunk in chunks)
    assert all(chunk.chunk_id for chunk in chunks)
    assert all("SAMPLE SOP" in chunk.provenance_notice.upper() for chunk in chunks)
    assert len(actions) >= 1

    # Reload from persisted disk files without rebuilding
    reloaded = LocalFAISSSOPStore(settings)
    assert reloaded.is_ready is True
    reloaded_chunks, _ = reloaded.query("CRITICAL_UNDERESTIMATED overshoot acceleration", top_k=2)
    assert len(reloaded_chunks) == 2
    assert any(chunk.doc_id == "NWCG_PMS_461_Section_2.3" for chunk in reloaded_chunks)


async def test_planner_generates_pending_verification_triage_with_citations(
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

    triage = await client.post(
        "/api/v1/triage/WF-2026-VIAG-009/generate",
        json={"top_k": 3},
    )
    assert triage.status_code == 201
    body = triage.json()
    decision = body["triage_decision"]
    assert decision["threat_level"] == "CRITICAL_EVACUATION"
    assert decision["human_approval_status"] == "PENDING_VERIFICATION"
    assert decision["calculated_ros_m_per_s"] > 0.0
    assert len(decision["retrieved_sops"]) == 3
    assert decision["retrieved_sops"][0]["doc_id"] in decision["explainable_rationale"]
    assert len(decision["recommended_actions"]) >= 1

    # Confirm Incident Detail snapshot now surfaces persisted triage plans
    detail = await client.get("/api/v1/incidents/WF-2026-VIAG-009")
    assert detail.status_code == 200
    assert len(detail.json()["triage_plans"]) == 1


async def test_planner_rejects_triage_before_simulation(client: httpx.AsyncClient) -> None:
    ingest = await client.post(
        "/api/v1/telemetry/ingest",
        json={"scenario_id": "WF-2026-TIMBER-002"},
    )
    assert ingest.status_code == 201

    triage = await client.post("/api/v1/triage/WF-2026-TIMBER-002/generate")
    assert triage.status_code == 409
    assert triage.json()["error"]["code"] == "SIMULATION_REQUIRED"
