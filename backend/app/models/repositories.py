"""SQLite repository abstractions isolating persistence from domain agents."""

from __future__ import annotations

import json
from typing import Any

import aiosqlite

from app.core.database import DatabaseManager
from app.models.schemas import (
    ApprovalAction,
    ApprovalAuditRecord,
    BroadcastChannel,
    BroadcastDeliveryRecord,
    ComparisonStatus,
    Coordinates,
    DataFreshness,
    DeliveryStatus,
    GeoJSONLineStringFeature,
    GeoJSONPolygonFeature,
    HumanApprovalStatus,
    IncidentRecord,
    RetrievedSOPChunk,
    RothermelMetadata,
    RouteAlgorithm,
    RouteRecord,
    ScreeningStatus,
    SimulationRecord,
    SourceProvenance,
    ThreatLevel,
    TriageDecision,
    TriagePlanRecord,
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


class TriageRepository:
    """Persistence operations for Planner Agent triage plans."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def create(self, record: TriagePlanRecord) -> TriagePlanRecord:
        """Persist a new triage plan."""
        decision = record.triage_decision
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO triage_plans (
                    plan_id,
                    event_id,
                    sim_id,
                    threat_level,
                    calculated_ros_m_per_s,
                    retrieved_sops_json,
                    explainable_rationale,
                    recommended_actions_json,
                    human_approval_status,
                    revision_number,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.plan_id,
                    record.event_id,
                    record.sim_id,
                    decision.threat_level,
                    decision.calculated_ros_m_per_s,
                    json.dumps([sop.model_dump() for sop in decision.retrieved_sops]),
                    decision.explainable_rationale,
                    json.dumps(decision.recommended_actions),
                    decision.human_approval_status.value,
                    record.revision_number,
                    record.created_at,
                    record.updated_at,
                ),
            )
            await conn.commit()
        return record

    async def get(self, plan_id: str) -> TriagePlanRecord | None:
        """Fetch a single triage plan by plan_id."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM triage_plans WHERE plan_id = ?",
                (plan_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            return self._row_to_record(row) if row is not None else None

    async def list_for_event(self, event_id: str) -> list[TriagePlanRecord]:
        """List all triage plans for an incident ordered chronologically."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM triage_plans WHERE event_id = ? ORDER BY created_at ASC",
                (event_id,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    async def update_governance_state(
        self,
        *,
        plan_id: str,
        status: HumanApprovalStatus,
        updated_at: str,
        recommended_actions: list[str] | None = None,
        explainable_rationale: str | None = None,
    ) -> TriagePlanRecord | None:
        """Update approval state and optional IC modifications on a triage plan."""
        existing = await self.get(plan_id)
        if existing is None:
            return None

        new_actions = (
            recommended_actions
            if recommended_actions is not None
            else existing.triage_decision.recommended_actions
        )
        new_rationale = (
            explainable_rationale
            if explainable_rationale is not None
            else existing.triage_decision.explainable_rationale
        )

        async with self._db.connect() as conn:
            await conn.execute(
                """
                UPDATE triage_plans
                SET human_approval_status = ?,
                    recommended_actions_json = ?,
                    explainable_rationale = ?,
                    updated_at = ?
                WHERE plan_id = ?
                """,
                (
                    status.value,
                    json.dumps(new_actions),
                    new_rationale,
                    updated_at,
                    plan_id,
                ),
            )
            await conn.commit()
        return await self.get(plan_id)

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> TriagePlanRecord:
        sops_raw = json.loads(row["retrieved_sops_json"])
        actions_raw = json.loads(row["recommended_actions_json"])
        return TriagePlanRecord(
            plan_id=row["plan_id"],
            event_id=row["event_id"],
            sim_id=row["sim_id"],
            revision_number=row["revision_number"],
            triage_decision=TriageDecision(
                threat_level=row["threat_level"],
                calculated_ros_m_per_s=row["calculated_ros_m_per_s"],
                retrieved_sops=[RetrievedSOPChunk.model_validate(item) for item in sops_raw],
                explainable_rationale=row["explainable_rationale"],
                recommended_actions=actions_raw,
                human_approval_status=HumanApprovalStatus(row["human_approval_status"]),
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class ApprovalAuditRepository:
    """Persistence operations for Incident Commander governance audit entries."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def create(self, record: ApprovalAuditRecord) -> ApprovalAuditRecord:
        """Insert a new immutable approval audit record."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO approval_audit (
                    audit_id,
                    plan_id,
                    actor_id,
                    action,
                    comments,
                    modifications_json,
                    client_action_id,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    record.plan_id,
                    record.actor_id,
                    record.action.value,
                    record.comments,
                    json.dumps(record.modifications) if record.modifications is not None else None,
                    record.client_action_id,
                    record.created_at,
                ),
            )
            await conn.commit()
        return record

    async def get_by_client_action_id(self, client_action_id: str) -> ApprovalAuditRecord | None:
        """Lookup an audit record by offline Edge Sync idempotency key."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM approval_audit WHERE client_action_id = ?",
                (client_action_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            return self._row_to_record(row) if row is not None else None

    async def list_for_plan(self, plan_id: str) -> list[ApprovalAuditRecord]:
        """List audit records for a given triage plan."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM approval_audit WHERE plan_id = ? ORDER BY created_at ASC",
                (plan_id,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> ApprovalAuditRecord:
        mods_raw = row["modifications_json"]
        return ApprovalAuditRecord(
            audit_id=row["audit_id"],
            plan_id=row["plan_id"],
            actor_id=row["actor_id"],
            action=ApprovalAction(row["action"]),
            comments=row["comments"],
            modifications=json.loads(mods_raw) if mods_raw else None,
            client_action_id=row["client_action_id"],
            created_at=row["created_at"],
        )


class BroadcastRepository:
    """Persistence operations for multi-channel alert deliveries and retry buffer."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def create(self, record: BroadcastDeliveryRecord) -> BroadcastDeliveryRecord:
        """Persist a new outbound channel delivery record."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO broadcast_deliveries (
                    delivery_id,
                    plan_id,
                    channel,
                    payload_json,
                    status,
                    attempts,
                    last_error,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.delivery_id,
                    record.plan_id,
                    record.channel.value,
                    json.dumps(record.payload),
                    record.status.value,
                    record.attempts,
                    record.last_error,
                    record.updated_at,
                ),
            )
            await conn.commit()
        return record

    async def list_pending_retries(self) -> list[BroadcastDeliveryRecord]:
        """Return all deliveries waiting in queued or retrying state."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                """
                SELECT * FROM broadcast_deliveries
                WHERE status IN ('queued', 'retrying')
                ORDER BY updated_at ASC
                """,
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    async def list_for_plan(self, plan_id: str) -> list[BroadcastDeliveryRecord]:
        """Return all delivery records associated with a triage plan."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM broadcast_deliveries WHERE plan_id = ? ORDER BY updated_at ASC",
                (plan_id,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    async def update_status(
        self,
        *,
        delivery_id: str,
        status: DeliveryStatus,
        attempts: int,
        last_error: str | None,
        updated_at: str,
    ) -> BroadcastDeliveryRecord | None:
        """Update delivery status and attempt counter."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                UPDATE broadcast_deliveries
                SET status = ?, attempts = ?, last_error = ?, updated_at = ?
                WHERE delivery_id = ?
                """,
                (status.value, attempts, last_error, updated_at, delivery_id),
            )
            await conn.commit()
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM broadcast_deliveries WHERE delivery_id = ?",
                (delivery_id,),
            ) as cursor,
        ):
            row = await cursor.fetchone()
            return self._row_to_record(row) if row is not None else None

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> BroadcastDeliveryRecord:
        return BroadcastDeliveryRecord(
            delivery_id=row["delivery_id"],
            plan_id=row["plan_id"],
            channel=BroadcastChannel(row["channel"]),
            payload=json.loads(row["payload_json"]),
            status=DeliveryStatus(row["status"]),
            attempts=row["attempts"],
            last_error=row["last_error"],
            updated_at=row["updated_at"],
        )


class RouteRepository:
    """Persistence operations for Responder Agent computed routes."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def create(self, record: RouteRecord) -> RouteRecord:
        """Persist a computed safe responder route."""
        async with self._db.connect() as conn:
            await conn.execute(
                """
                INSERT INTO responder_routes (
                    route_id,
                    event_id,
                    algorithm,
                    origin_json,
                    destination_json,
                    path_geojson,
                    total_cost,
                    avoided_zones_count,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.route_id,
                    record.event_id,
                    record.algorithm.value,
                    json.dumps(
                        {
                            "node": record.origin_node,
                            "coordinates": record.origin.model_dump(),
                        }
                    ),
                    json.dumps(
                        {
                            "node": record.destination_node,
                            "coordinates": record.destination.model_dump(),
                        }
                    ),
                    record.path_geojson.model_dump_json(),
                    record.total_cost,
                    record.avoided_zones_count,
                    record.created_at,
                ),
            )
            await conn.commit()
        return record

    async def list_for_event(self, event_id: str) -> list[RouteRecord]:
        """List all computed routes for a wildfire incident."""
        async with (
            self._db.connect() as conn,
            conn.execute(
                "SELECT * FROM responder_routes WHERE event_id = ? ORDER BY created_at ASC",
                (event_id,),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> RouteRecord:
        origin_data = json.loads(row["origin_json"])
        dest_data = json.loads(row["destination_json"])
        path_geojson = GeoJSONLineStringFeature.model_validate_json(row["path_geojson"])
        props = path_geojson.properties
        return RouteRecord(
            route_id=row["route_id"],
            event_id=row["event_id"],
            algorithm=RouteAlgorithm(row["algorithm"]),
            origin_node=origin_data["node"],
            destination_node=dest_data["node"],
            origin=Coordinates.model_validate(origin_data["coordinates"]),
            destination=Coordinates.model_validate(dest_data["coordinates"]),
            path_nodes=list(props.get("path_nodes", [])),
            path_geojson=path_geojson,
            total_distance_m=float(props.get("total_distance_m", 0.0)),
            total_cost=row["total_cost"],
            avoided_zones_count=row["avoided_zones_count"],
            computation_ms=float(props.get("computation_ms", 0.0)),
            created_at=row["created_at"],
        )
