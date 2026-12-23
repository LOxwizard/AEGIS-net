"""Async SQLite connection manager and canonical schema initialization (KB-BE-002)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

SCHEMA_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS incidents (
    event_id TEXT PRIMARY KEY,
    ingested_at TEXT NOT NULL,
    data_freshness TEXT NOT NULL,
    screening_status TEXT NOT NULL,
    screening_reason TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    source_metadata_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulations (
    sim_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    ros_m_per_s REAL NOT NULL,
    projected_radius_m REAL NOT NULL,
    projected_area_m2 REAL NOT NULL DEFAULT 0.0,
    predicted_geojson TEXT NOT NULL,
    observed_geojson TEXT,
    vision_summary_json TEXT NOT NULL,
    rothermel_metadata_json TEXT NOT NULL DEFAULT '{}',
    threat_level TEXT NOT NULL DEFAULT 'LEVEL_1_LOW',
    delta_t_seconds INTEGER NOT NULL,
    comparison_status TEXT NOT NULL DEFAULT 'PENDING',
    overshoot_ratio REAL,
    re_simulation_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES incidents (event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS triage_plans (
    plan_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    sim_id TEXT NOT NULL,
    threat_level TEXT NOT NULL,
    calculated_ros_m_per_s REAL NOT NULL,
    retrieved_sops_json TEXT NOT NULL,
    explainable_rationale TEXT NOT NULL,
    recommended_actions_json TEXT NOT NULL,
    human_approval_status TEXT NOT NULL,
    revision_number INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES incidents (event_id) ON DELETE CASCADE,
    FOREIGN KEY (sim_id) REFERENCES simulations (sim_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approval_audit (
    audit_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    comments TEXT NOT NULL DEFAULT '',
    modifications_json TEXT,
    client_action_id TEXT UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES triage_plans (plan_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS broadcast_deliveries (
    delivery_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES triage_plans (plan_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS responder_routes (
    route_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    origin_json TEXT NOT NULL,
    destination_json TEXT NOT NULL,
    path_geojson TEXT NOT NULL,
    total_cost REAL NOT NULL,
    avoided_zones_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES incidents (event_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_simulations_event_id ON simulations (event_id);
CREATE INDEX IF NOT EXISTS idx_triage_plans_event_id ON triage_plans (event_id);
CREATE INDEX IF NOT EXISTS idx_broadcast_deliveries_status ON broadcast_deliveries (status);
CREATE INDEX IF NOT EXISTS idx_responder_routes_event_id ON responder_routes (event_id);
"""


class DatabaseManager:
    """Manages SQLite connections and idempotent schema initialization."""

    def __init__(self, db_path: str | Path) -> None:
        self._raw_path = str(db_path)
        self._path: Path | None = None if self._raw_path == ":memory:" else Path(self._raw_path)

    @property
    def db_path(self) -> str:
        """Return string path passed to aiosqlite."""
        return self._raw_path

    async def initialize(self) -> None:
        """Create parent directories (if file-backed) and initialize all 6 canonical tables."""
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        async with self.connect() as conn:
            await conn.executescript(SCHEMA_DDL)
            await conn.commit()

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Open an aiosqlite connection with foreign keys and dict-like Row access."""
        conn = await aiosqlite.connect(self._raw_path)
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
        finally:
            await conn.close()

    async def ping(self) -> bool:
        """Verify SQLite connectivity for /health readiness checks."""
        try:
            async with self.connect() as conn, conn.execute("SELECT 1") as cursor:
                row = await cursor.fetchone()
                return row is not None and row[0] == 1
        except (aiosqlite.Error, OSError):
            return False
