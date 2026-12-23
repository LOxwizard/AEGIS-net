"""Shared pytest fixtures providing isolated SQLite/FAISS apps and async HTTP clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
async def test_settings(tmp_path: Path) -> Settings:
    """Create isolated backend settings backed by temporary SQLite and FAISS directories."""
    db_file = tmp_path / "test_aegis_net.db"
    faiss_dir = tmp_path / "faiss_index"
    return Settings(
        database_path=str(db_file),
        faiss_index_dir=str(faiss_dir),
        celery_task_always_eager=True,
    )


@pytest.fixture
async def client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Provide an AsyncClient wired to a freshly initialized FastAPI application."""
    application = create_app(test_settings)
    await application.state.db.initialize()
    application.state.sop_store.ensure_loaded()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
