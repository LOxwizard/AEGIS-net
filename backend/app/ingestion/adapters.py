"""Multi-modal data source adapters with deterministic offline replay fallback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.models.schemas import DataFreshness, SourceProvenance, WildfireTelemetry

DEFAULT_SOURCES = ["NASA_FIRMS", "NOAA", "SENTINEL_2_SWIR", "FLAME_UAV"]


class SampleScenarioStore:
    """Loads deterministic offline replay fixtures from backend/data/samples/scenarios.json."""

    def __init__(self, samples_dir: Path) -> None:
        self._scenarios_file = samples_dir / "scenarios.json"

    def _load(self) -> dict[str, Any]:
        if not self._scenarios_file.exists():
            raise NotFoundError(
                f"Sample scenario file not found at {self._scenarios_file}.",
                code="SCENARIO_STORE_MISSING",
            )
        return json.loads(self._scenarios_file.read_text(encoding="utf-8"))

    def get_scenario(self, scenario_id: str) -> dict[str, Any]:
        """Return a named telemetry replay scenario."""
        data = self._load()
        scenarios: dict[str, Any] = data.get("scenarios", {})
        if scenario_id not in scenarios:
            raise NotFoundError(
                f"Unknown scenario_id '{scenario_id}'.",
                code="SCENARIO_NOT_FOUND",
                details={"available_scenarios": sorted(scenarios.keys())},
            )
        return scenarios[scenario_id]

    def get_observation(self, observation_id: str) -> dict[str, Any]:
        """Return a named delta-T observation fixture."""
        data = self._load()
        observations: dict[str, Any] = data.get("observations", {})
        if observation_id not in observations:
            raise NotFoundError(
                f"Unknown observed_scenario_id '{observation_id}'.",
                code="OBSERVATION_SCENARIO_NOT_FOUND",
                details={"available_observations": sorted(observations.keys())},
            )
        return observations[observation_id]


class MultiModalAdapterHub:
    """Coordinates source provenance across NASA FIRMS, NOAA, Sentinel-2 SWIR, and FLAME UAV."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store = SampleScenarioStore(settings.resolved_path(settings.samples_dir))

    @property
    def scenario_store(self) -> SampleScenarioStore:
        """Expose sample scenario loader for replay and delta-T tests."""
        return self._store

    async def load_replay_scenario(
        self,
        scenario_id: str,
    ) -> tuple[str, WildfireTelemetry, list[str], list[SourceProvenance], DataFreshness]:
        """Load a deterministic offline replay scenario with full source provenance."""
        scenario = self._store.get_scenario(scenario_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        sources: list[str] = list(scenario.get("sources", DEFAULT_SOURCES))
        telemetry = WildfireTelemetry.model_validate(scenario["telemetry"])
        provenance = [
            SourceProvenance(
                source_name=src,
                fetched_at=now_iso,
                mode=DataFreshness.SIMULATED_REPLAY,
            )
            for src in sources
        ]
        return (
            scenario.get("event_id", scenario_id),
            telemetry,
            sources,
            provenance,
            DataFreshness.SIMULATED_REPLAY,
        )

    async def build_direct_provenance(
        self,
        *,
        sources: list[str] | None,
        requested_freshness: DataFreshness | None,
    ) -> tuple[list[str], list[SourceProvenance], DataFreshness]:
        """Attach explicit provenance and freshness metadata to direct telemetry payloads."""
        now_iso = datetime.now(timezone.utc).isoformat()
        resolved_sources = sources if sources else list(DEFAULT_SOURCES)
        freshness = requested_freshness or DataFreshness.LIVE

        # Verify optional NASA FIRMS live availability only if explicitly configured with an API key
        # and requested as LIVE; never fail if offline or unreachable.
        provenance: list[SourceProvenance] = []
        for src in resolved_sources:
            mode = freshness
            if (
                src == "NASA_FIRMS"
                and freshness == DataFreshness.LIVE
                and not self._settings.nasa_firms_api_key
            ):
                # Direct telemetry submitted by operator/client without live FIRMS key retains
                # caller's freshness flag if explicitly supplied, otherwise marks as cached.
                mode = requested_freshness or DataFreshness.CACHED
            provenance.append(SourceProvenance(source_name=src, fetched_at=now_iso, mode=mode))

        effective_freshness = (
            requested_freshness
            if requested_freshness is not None
            else (
                DataFreshness.LIVE
                if all(item.mode == DataFreshness.LIVE for item in provenance)
                else DataFreshness.CACHED
            )
        )
        return resolved_sources, provenance, effective_freshness

    async def probe_noaa_point_optional(self, lat: float, lon: float) -> dict[str, Any] | None:
        """Best-effort live NOAA weather point probe; returns None on any offline failure."""
        url = f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
        headers = {"User-Agent": self._settings.noaa_user_agent}
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                response = await client.get(url, headers=headers)
                if response.status_code == 200:
                    return response.json()
        except (httpx.HTTPError, OSError, ValueError):
            return None
        return None
