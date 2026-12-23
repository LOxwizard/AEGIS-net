"""Simulator Agent orchestration service (Rothermel ROS + Vision + delta-T loop)."""

from __future__ import annotations

import math
import time
import uuid
from datetime import datetime, timezone

from app.agents.simulator.feedback import (
    estimate_polygon_area_and_radius_m,
    evaluate_delta_t_comparison,
)
from app.agents.simulator.rothermel import (
    build_elliptical_perimeter_geojson,
    compute_rothermel_spread,
)
from app.agents.simulator.vision import run_vision_pipeline
from app.core.config import Settings
from app.core.errors import ConflictError, NotFoundError
from app.core.logging import log_stage
from app.ingestion.adapters import SampleScenarioStore
from app.models.repositories import IncidentRepository, SimulationRepository
from app.models.schemas import (
    ComparisonStatus,
    GeoJSONPolygonFeature,
    ScreeningStatus,
    SimulationCompareRequest,
    SimulationCompareResponse,
    SimulationRecord,
    SimulationRunRequest,
    WindVector,
)


class SimulatorService:
    """Coordinates physics fire-spread simulation, vision analysis, and delta-T feedback."""

    def __init__(
        self,
        *,
        incident_repo: IncidentRepository,
        simulation_repo: SimulationRepository,
        settings: Settings,
    ) -> None:
        self._incident_repo = incident_repo
        self._simulation_repo = simulation_repo
        self._settings = settings
        self._scenario_store = SampleScenarioStore(settings.resolved_path(settings.samples_dir))

    async def run_simulation(
        self,
        request: SimulationRunRequest,
        *,
        wind_vector_override: WindVector | None = None,
    ) -> SimulationRecord:
        """Run Rothermel ROS + U-Net/YOLOv8 pipeline for a confirmed wildfire incident."""
        started = time.perf_counter()
        incident = await self._incident_repo.get(request.event_id)
        if incident is None:
            raise NotFoundError(
                f"Incident '{request.event_id}' not found.",
                code="INCIDENT_NOT_FOUND",
                details={"event_id": request.event_id},
            )

        if incident.screening_status == ScreeningStatus.FILTERED_FALSE_POSITIVE:
            raise ConflictError(
                f"Cannot run wildfire spread simulation for filtered false-positive incident "
                f"'{request.event_id}'.",
                code="FALSE_POSITIVE_INCIDENT",
                details={
                    "event_id": request.event_id,
                    "screening_reason": incident.screening_reason,
                },
            )

        telemetry = incident.telemetry
        if wind_vector_override is not None:
            telemetry = telemetry.model_copy(update={"wind_vector": wind_vector_override})

        rothermel_res = compute_rothermel_spread(
            telemetry=telemetry,
            delta_t_seconds=request.delta_t_seconds,
            event_id=incident.event_id,
            slope_deg_override=request.slope_deg,
            fuel_moisture_pct_override=request.fuel_moisture_pct,
            baseline_radius_m=request.baseline_radius_m,
        )

        vision_summary = run_vision_pipeline(
            event_id=incident.event_id,
            telemetry=telemetry,
            ros_m_per_s=rothermel_res.ros_m_per_s,
            settings=self._settings,
            baseline_radius_m=request.baseline_radius_m,
        )

        sim_id = f"SIM-{incident.event_id}-{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        record = SimulationRecord(
            sim_id=sim_id,
            event_id=incident.event_id,
            ros_m_per_s=rothermel_res.ros_m_per_s,
            projected_radius_m=rothermel_res.projected_radius_m,
            projected_area_m2=rothermel_res.projected_area_m2,
            predicted_geojson=rothermel_res.predicted_geojson,
            observed_geojson=vision_summary.unet.observed_perimeter_geojson,
            vision_summary=vision_summary,
            rothermel_metadata=rothermel_res.metadata,
            threat_level=vision_summary.yolo.threat_level,
            delta_t_seconds=request.delta_t_seconds,
            comparison_status=ComparisonStatus.PENDING,
            overshoot_ratio=None,
            re_simulation_id=None,
            created_at=now_iso,
            elapsed_ms=round(elapsed_ms, 2),
        )
        await self._simulation_repo.create(record)
        log_stage(
            event_id=incident.event_id,
            stage="simulation",
            elapsed_ms=elapsed_ms,
            sim_id=sim_id,
            ros_m_per_s=record.ros_m_per_s,
            threat_level=record.threat_level.value,
        )
        return record

    async def compare_observation(
        self,
        sim_id: str,
        request: SimulationCompareRequest,
    ) -> SimulationCompareResponse:
        """Compare observed perimeter Obs1 against predicted Sim1 and re-simulate if needed."""
        started = time.perf_counter()
        sim = await self._simulation_repo.get(sim_id)
        if sim is None:
            raise NotFoundError(
                f"Simulation '{sim_id}' not found.",
                code="SIMULATION_NOT_FOUND",
                details={"sim_id": sim_id},
            )

        incident = await self._incident_repo.get(sim.event_id)
        if incident is None:
            raise NotFoundError(
                f"Parent incident '{sim.event_id}' not found.",
                code="INCIDENT_NOT_FOUND",
                details={"event_id": sim.event_id},
            )

        updated_wind = request.updated_wind_vector
        observed_geojson: GeoJSONPolygonFeature
        if request.observed_geojson is not None:
            observed_geojson = request.observed_geojson
            observed_area_m2, observed_radius_m = estimate_polygon_area_and_radius_m(
                observed_geojson
            )
        else:
            if request.observed_radius_m is not None:
                observed_radius_m = request.observed_radius_m
            else:
                assert request.observed_scenario_id is not None
                fixture = self._scenario_store.get_observation(request.observed_scenario_id)
                scale = float(fixture["scale_vs_predicted"])
                observed_radius_m = round(sim.projected_radius_m * scale, 2)
                if updated_wind is None and "updated_wind_vector" in fixture:
                    updated_wind = WindVector.model_validate(fixture["updated_wind_vector"])

            observed_area_m2 = round(math.pi * (observed_radius_m**2), 2)
            observed_geojson = build_elliptical_perimeter_geojson(
                center_lat=incident.telemetry.coordinates.lat,
                center_lon=incident.telemetry.coordinates.lon,
                semi_major_m=observed_radius_m,
                semi_minor_m=observed_radius_m,
                downwind_shift_m=0.0,
                direction_deg=(updated_wind or incident.telemetry.wind_vector).direction_deg,
                properties={
                    "event_id": sim.event_id,
                    "perimeter_type": "observed_obs1",
                    "observed_radius_m": observed_radius_m,
                },
            )

        evaluation = evaluate_delta_t_comparison(
            predicted_radius_m=sim.projected_radius_m,
            predicted_area_m2=sim.projected_area_m2,
            observed_radius_m=observed_radius_m,
            observed_area_m2=observed_area_m2,
        )

        re_simulation: SimulationRecord | None = None
        if evaluation.re_simulate:
            re_simulation = await self.run_simulation(
                SimulationRunRequest(
                    event_id=sim.event_id,
                    delta_t_seconds=sim.delta_t_seconds,
                    baseline_radius_m=evaluation.observed_radius_m,
                ),
                wind_vector_override=updated_wind,
            )

        await self._simulation_repo.update_comparison(
            sim_id=sim.sim_id,
            observed_geojson=observed_geojson,
            comparison_status=evaluation.comparison_status,
            overshoot_ratio=evaluation.overshoot_ratio,
            re_simulation_id=re_simulation.sim_id if re_simulation else None,
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        log_stage(
            event_id=sim.event_id,
            stage="delta_t_comparison",
            elapsed_ms=elapsed_ms,
            sim_id=sim.sim_id,
            comparison_status=evaluation.comparison_status.value,
            overshoot_ratio=evaluation.overshoot_ratio,
            re_simulation_id=re_simulation.sim_id if re_simulation else None,
        )

        return SimulationCompareResponse(
            sim_id=sim.sim_id,
            event_id=sim.event_id,
            comparison_status=evaluation.comparison_status,
            model_on_track=evaluation.model_on_track,
            critical_acceleration=evaluation.critical_acceleration,
            re_simulate=evaluation.re_simulate,
            predicted_radius_m=evaluation.predicted_radius_m,
            observed_radius_m=evaluation.observed_radius_m,
            predicted_area_m2=evaluation.predicted_area_m2,
            observed_area_m2=evaluation.observed_area_m2,
            radius_delta_m=evaluation.radius_delta_m,
            overshoot_ratio=evaluation.overshoot_ratio,
            recommended_next_action=evaluation.recommended_next_action,
            re_simulation=re_simulation,
            elapsed_ms=round(elapsed_ms, 2),
        )
