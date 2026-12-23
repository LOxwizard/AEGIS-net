"""Shared pytest fixtures providing isolated SQLite apps and async HTTP clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
async def test_settings(tmp_path: Path) -> Settings:
    """Create isolated backend settings backed by a temporary SQLite database."""
    db_file = tmp_path / "test_aegis_net.db"
    return Settings(
        database_path=str(db_file),
        celery_task_always_eager=True,
    )


@pytest.fixture
async def client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Provide an AsyncClient wired to a freshly initialized FastAPI application."""
    application = create_app(test_settings)
    await application.state.db.initialize()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
