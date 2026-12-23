"""Protocol-formatted 4-channel alert formatters (Simulation-Only Payloads).

Safety Rule (01-instructions/AGENTS.md Tier 3 & backend/AGENTS.md Section 3.4):
AEGIS-Net is a capstone decision-support prototype. All Civil Siren, WEA, EAS/CAP,
and Tactical JSON payloads are structured simulation records only and are never
transmitted to live public warning networks.
"""

from __future__ import annotations

from app.models.schemas import (
    BroadcastChannelPayloads,
    CivilSirenPayload,
    EASCAPPayload,
    GeoJSONPolygonFeature,
    IncidentRecord,
    SimulationRecord,
    TacticalJSONPayload,
    TriagePlanRecord,
    WEAMobilePayload,
)

SIMULATION_NOTICE = (
    "SIMULATION PAYLOAD ONLY — Structured capstone output; never transmitted to live "
    "public warning systems."
)

CARDINAL_DIRECTIONS = (
    "NORTH",
    "NORTHEAST",
    "EAST",
    "SOUTHEAST",
    "SOUTH",
    "SOUTHWEST",
    "WEST",
    "NORTHWEST",
)


def degrees_to_cardinal(direction_deg: float) -> str:
    """Convert clockwise azimuth degrees into an 8-point cardinal direction."""
    index = int(((direction_deg % 360.0) + 22.5) // 45.0) % 8
    return CARDINAL_DIRECTIONS[index]


def format_broadcast_channels(
    *,
    plan: TriagePlanRecord,
    incident: IncidentRecord,
    simulation: SimulationRecord,
) -> BroadcastChannelPayloads:
    """Format an approved triage plan into Civil Siren, WEA, EAS/CAP, and Tactical JSON."""
    threat = plan.triage_decision.threat_level
    wind = incident.telemetry.wind_vector
    downwind_dir = degrees_to_cardinal(wind.direction_deg)
    evac_escape_dir = degrees_to_cardinal((wind.direction_deg + 90.0) % 360.0)

    is_critical = threat == "CRITICAL_EVACUATION"
    is_moderate = threat == "MODERATE_CONTAINMENT"

    siren_tone = "EVACUATE_ZONE_HIGH_PITCH" if is_critical else "ADVISORY_STEADY_TONE"
    siren_active = is_critical or is_moderate
    radius_km = 3.0 if is_critical else (1.5 if is_moderate else 0.75)

    civil_siren = CivilSirenPayload(
        tone=siren_tone,
        state=siren_active,
        zone_id=f"SECTOR-{incident.event_id}",
        simulation_notice=SIMULATION_NOTICE,
    )

    if is_critical:
        wea_text = (
            f"EMERGENCY ALERT: Fast-moving wildfire ({incident.event_id}) advancing "
            f"{downwind_dir}. Evacuate within {radius_km:.1f} km IMMEDIATELY heading "
            f"{evac_escape_dir}."
        )
        urgency = "Immediate"
        severity = "Extreme"
        headline = "Mandatory Wildfire Evacuation Advisory (Simulated)"
    elif is_moderate:
        wea_text = (
            f"WILDFIRE ADVISORY: Active fire ({incident.event_id}) moving {downwind_dir}. "
            f"Prepare for possible evacuation within {radius_km:.1f} km."
        )
        urgency = "Expected"
        severity = "Severe"
        headline = "Wildfire Containment & Preparedness Advisory (Simulated)"
    else:
        wea_text = (
            f"WILDFIRE NOTICE: Localized fire activity ({incident.event_id}). "
            f"Monitor official updates and keep access roads clear."
        )
        urgency = "Future"
        severity = "Moderate"
        headline = "Localized Wildfire Monitoring Notice (Simulated)"

    wea_mobile = WEAMobilePayload(
        text=wea_text,
        radius_km=radius_km,
        direction_hint=downwind_dir,
        simulation_notice=SIMULATION_NOTICE,
    )

    eas_cap = EASCAPPayload(
        identifier=f"AEGIS-EAS-{plan.plan_id}",
        urgency=urgency,
        severity=severity,
        headline=headline,
        description=plan.triage_decision.explainable_rationale,
        simulation_notice=SIMULATION_NOTICE,
    )

    tactical_feature = GeoJSONPolygonFeature(
        type="Feature",
        geometry=simulation.predicted_geojson.geometry,
        properties={
            **simulation.predicted_geojson.properties,
            "event_id": incident.event_id,
            "plan_id": plan.plan_id,
            "threat_level": threat,
            "human_approval_status": plan.triage_decision.human_approval_status.value,
        },
    )
    tactical_json = TacticalJSONPayload(
        geojson=tactical_feature,
        recommended_actions=list(plan.triage_decision.recommended_actions),
    )

    return BroadcastChannelPayloads(
        civil_siren=civil_siren,
        wea_mobile=wea_mobile,
        eas_cap=eas_cap,
        tactical_json=tactical_json,
    )
