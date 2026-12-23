"""Canonical normalization for incoming multi-modal wildfire telemetry."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.models.schemas import WildfireTelemetry

FUEL_TYPE_ALIASES: dict[str, str] = {
    "short grass": "Short Grass",
    "grass": "Short Grass",
    "timber litter": "Timber Litter",
    "timber": "Timber Litter",
    "dry dense brush": "Dry Dense Brush",
    "brush": "Dry Dense Brush",
    "chaparral": "Chaparral",
    "dry dense brush / chaparral": "Dry Dense Brush",
}


def normalize_fuel_type(raw_fuel: str) -> str:
    """Normalize known fuel-type labels while preserving unknown labels cleanly."""
    cleaned = " ".join(raw_fuel.strip().split())
    return FUEL_TYPE_ALIASES.get(cleaned.lower(), cleaned)


def normalize_telemetry(telemetry: WildfireTelemetry) -> WildfireTelemetry:
    """Normalize fuel type and wind direction azimuth to canonical ranges."""
    normalized_direction = telemetry.wind_vector.direction_deg % 360.0
    return telemetry.model_copy(
        update={
            "fuel_type": normalize_fuel_type(telemetry.fuel_type),
            "wind_vector": telemetry.wind_vector.model_copy(
                update={"direction_deg": round(normalized_direction, 2)}
            ),
        }
    )


def generate_event_id(now: datetime | None = None) -> str:
    """Generate a unique wildfire event identifier."""
    ts = now or datetime.now(timezone.utc)
    suffix = uuid.uuid4().hex[:6].upper()
    return f"WF-{ts.year}-{suffix}"
