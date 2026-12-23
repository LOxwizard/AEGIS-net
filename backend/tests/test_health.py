"""Health readiness and canonical API error envelope tests."""

from __future__ import annotations

import httpx


async def test_health_reports_sqlite_and_runtime_modes(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "aegis-net-backend"
    deps = body["dependencies"]
    assert deps["sqlite"] == "ok"
    assert deps["celery_mode"] == "eager_local"
    assert deps["vision_unet_mode"] == "deterministic_fallback"
    assert deps["vision_yolo_mode"] == "deterministic_fallback"
    assert deps["faiss_index_ready"] is False


async def test_not_found_uses_canonical_error_envelope(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/v1/incidents/WF-DOES-NOT-EXIST")
    assert response.status_code == 404
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "INCIDENT_NOT_FOUND"
    assert body["error"]["details"]["event_id"] == "WF-DOES-NOT-EXIST"


async def test_validation_error_uses_canonical_error_envelope(client: httpx.AsyncClient) -> None:
    response = await client.post("/api/v1/telemetry/ingest", json={})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert isinstance(body["error"]["details"], list)
