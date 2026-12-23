"""False-positive wildfire screening rules (KB-APP-002 Rule 1, Domain-Safety Critical)."""

from __future__ import annotations

from dataclasses import dataclass

from app.models.schemas import ScreeningStatus, WildfireTelemetry

# Minimum thermal Fire Radiative Power (MW) required to confirm active wildfire combustion.
FRP_CONFIRMED_THRESHOLD_MW: float = 10.0


@dataclass(frozen=True)
class ScreeningDecision:
    """Structured result of multi-modal false-positive wildfire screening."""

    status: ScreeningStatus
    reason: str


def screen_wildfire_telemetry(telemetry: WildfireTelemetry) -> ScreeningDecision:
    """Screen normalized wildfire telemetry against false-positive criteria.

    Confirmed wildfire requires co-located evidence across ALL three signals and
    must not match a known static industrial heat source:
      1. Thermal anomaly with fire_radiative_power_mw > 10.0 MW
      2. Positive Sentinel-2 / infrared SWIR signature (swir_signature == True)
      3. Active smoke plume detection (smoke_plume_detected == True)
    """
    if telemetry.is_known_industrial_source:
        return ScreeningDecision(
            status=ScreeningStatus.FILTERED_FALSE_POSITIVE,
            reason=(
                "Filtered false positive: telemetry matches a known static industrial "
                "heat source and is excluded from wildfire evacuation triggers."
            ),
        )

    if telemetry.fire_radiative_power_mw <= 0.0 and not telemetry.swir_signature:
        return ScreeningDecision(
            status=ScreeningStatus.FILTERED_FALSE_POSITIVE,
            reason=(
                "Filtered false positive: 0.0 MW thermal FRP with no SWIR fire signature "
                "indicates solar glare or cloud reflection."
            ),
        )

    unmet: list[str] = []
    if telemetry.fire_radiative_power_mw <= FRP_CONFIRMED_THRESHOLD_MW:
        unmet.append(
            f"FRP {telemetry.fire_radiative_power_mw:.1f} MW <= "
            f"{FRP_CONFIRMED_THRESHOLD_MW:.1f} MW threshold"
        )
    if not telemetry.swir_signature:
        unmet.append("missing SWIR infrared fire signature")
    if not telemetry.smoke_plume_detected:
        unmet.append("no active smoke plume detected")

    if unmet:
        return ScreeningDecision(
            status=ScreeningStatus.FILTERED_FALSE_POSITIVE,
            reason=f"Filtered false positive: unmet co-location criteria ({'; '.join(unmet)}).",
        )

    return ScreeningDecision(
        status=ScreeningStatus.CONFIRMED_WILDFIRE,
        reason=(
            f"Confirmed wildfire: co-located thermal anomaly "
            f"(FRP={telemetry.fire_radiative_power_mw:.1f} MW > "
            f"{FRP_CONFIRMED_THRESHOLD_MW:.1f} MW), positive SWIR signature, "
            f"and active smoke plume verified."
        ),
    )
