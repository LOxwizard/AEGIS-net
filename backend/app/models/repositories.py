"""SQLite repository abstractions isolating persistence from domain agents."""

from __future__ import annotations

import json
from typing import Any

import aiosqlite

from app.core.database import DatabaseManager
from app.models.schemas import (
    ComparisonStatus,
    DataFreshness,
    GeoJSONPolygonFeature,
    IncidentRecord,
    RothermelMetadata,
    ScreeningStatus,
    SimulationRecord,
    SourceProvenance,
    ThreatLevel,
    VisionSummary,
    WildfireTelemetry,
)


class IncidentRepository:
    """Persistence operations for normalized wildfire incidents."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def upsert(self, record: IncidentRecord) -> IncidentRecord:
        """Insert or update an incident row."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO incidents (
                    event_id,
                    ingested_at,
                    data_freshness,
                    screening_status,
                    screening_reason,
                    telemetry_json,
                    sources_json,
                    source_metadata_json,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    ingested_at = excluded.ingested_at,
                    data_freshness = excluded.data_freshness,
                    screening_status = excluded.screening_status,
                    screening_reason = excluded.screening_reason,
                    telemetry_json = excluded.telemetry_json,
                    sources_json = excluded.sources_json,
                    source_metadata_json = excluded.source_metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.event_id,
                    record.ingested_at,
                    record.data_freshness.value,
                    record.screening_status.value,
                    record.screening_reason,
                    record.telemetry.model_dump_json(),
                    json.dumps(record.sources),
                    json.dumps([item.model_dump() for item in record.source_metadata]),
                    record.updated_at,
                ),
            )
            await conn.commit()
        return record

    async def get(self, event_id: str) -> IncidentRecord | None:
        """Fetch a single incident by event_id."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM incidents WHERE event_id = ?",
                (event_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            return self._row_to_record(row) if row is not None else None

    async def list_all(self, limit: int = 100) -> list[IncidentRecord]:
        """List incidents ordered by most recently updated."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM incidents ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> IncidentRecord:
        metadata_raw: list[dict[str, Any]] = json.loads(row["source_metadata_json"] or "[]")
        return IncidentRecord(
            event_id=row["event_id"],
            ingested_at=row["ingested_at"],
            data_freshness=DataFreshness(row["data_freshness"]),
            screening_status=ScreeningStatus(row["screening_status"]),
            screening_reason=row["screening_reason"],
            telemetry=WildfireTelemetry.model_validate_json(row["telemetry_json"]),
            sources=json.loads(row["sources_json"]),
            source_metadata=[SourceProvenance.model_validate(item) for item in metadata_raw],
            updated_at=row["updated_at"],
        )


class SimulationRepository:
    """Persistence operations for Simulator Agent runs and delta-T comparisons."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def create(self, record: SimulationRecord) -> SimulationRecord:
        """Persist a new simulation run."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO simulations (
                    sim_id,
                    event_id,
                    ros_m_per_s,
                    projected_radius_m,
                    projected_area_m2,
                    predicted_geojson,
                    observed_geojson,
                    vision_summary_json,
                    rothermel_metadata_json,
                    threat_level,
                    delta_t_seconds,
                    comparison_status,
                    overshoot_ratio,
                    re_simulation_id,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.sim_id,
                    record.event_id,
                    record.ros_m_per_s,
                    record.projected_radius_m,
                    record.projected_area_m2,
                    record.predicted_geojson.model_dump_json(),
                    record.observed_geojson.model_dump_json() if record.observed_geojson else None,
                    record.vision_summary.model_dump_json(),
                    record.rothermel_metadata.model_dump_json(),
                    record.threat_level.value,
                    record.delta_t_seconds,
                    record.comparison_status.value,
                    record.overshoot_ratio,
                    record.re_simulation_id,
                    record.created_at,
                ),
            )
            await conn.commit()
        return record

    async def get(self, sim_id: str) -> SimulationRecord | None:
        """Fetch a single simulation run by sim_id."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM simulations WHERE sim_id = ?",
                (sim_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            return self._row_to_record(row) if row is not None else None

    async def list_for_event(self, event_id: str) -> list[SimulationRecord]:
        """List all simulations for an incident ordered chronologically."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM simulations WHERE event_id = ? ORDER BY created_at ASC",
                (event_id,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    async def update_comparison(
        self,
        *,
        sim_id: str,
        observed_geojson: GeoJSONPolygonFeature,
        comparison_status: ComparisonStatus,
        overshoot_ratio: float,
        re_simulation_id: str | None = None,
    ) -> None:
        """Persist delta-T comparison results onto an existing simulation record."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                UPDATE simulations
                SET observed_geojson = ?,
                    comparison_status = ?,
                    overshoot_ratio = ?,
                    re_simulation_id = ?
                WHERE sim_id = ?
                """,
                (
                    observed_geojson.model_dump_json(),
                    comparison_status.value,
                    overshoot_ratio,
                    re_simulation_id,
                    sim_id,
                ),
            )
            await conn.commit()

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> SimulationRecord:
        observed_raw = row["observed_geojson"]
        return SimulationRecord(
            sim_id=row["sim_id"],
            event_id=row["event_id"],
            ros_m_per_s=row["ros_m_per_s"],
            projected_radius_m=row["projected_radius_m"],
            projected_area_m2=row["projected_area_m2"],
            predicted_geojson=GeoJSONPolygonFeature.model_validate_json(row["predicted_geojson"]),
            observed_geojson=(
                GeoJSONPolygonFeature.model_validate_json(observed_raw) if observed_raw else None
            ),
            vision_summary=VisionSummary.model_validate_json(row["vision_summary_json"]),
            rothermel_metadata=RothermelMetadata.model_validate_json(
                row["rothermel_metadata_json"]
            ),
            threat_level=ThreatLevel(row["threat_level"]),
            delta_t_seconds=row["delta_t_seconds"],
            comparison_status=ComparisonStatus(row["comparison_status"]),
            overshoot_ratio=row["overshoot_ratio"],
            re_simulation_id=row["re_simulation_id"],
            created_at=row["created_at"],
        )
