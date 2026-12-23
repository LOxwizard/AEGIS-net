"""Rothermel (1972) surface fire spread model and GeoJSON perimeter projector.

Domain-Safety Critical Module:
- Implements Rothermel (1972) equation:
      ROS = (I_R * xi * (1 + phi_w + phi_s)) / (rho_b * epsilon * Q_ig)
- Empirical Rothermel coefficients (C, B, E, A, Gamma'_max, xi, phi_s, Q_ig) are evaluated
  in the original published English units (ft, lb, min, BTU) and converted strictly to SI
  outputs (m/s, kW/m^2, m, m^2) so unit consistency is preserved.
- Fuel presets follow standard Anderson (1982) / NFFL reference models (Models 1, 4, 8)
  for capstone decision-support prototyping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.models.schemas import (
    GeoJSONPolygonFeature,
    GeoJSONPolygonGeometry,
    RothermelMetadata,
    WildfireTelemetry,
)

# Unit conversion factors
METERS_PER_FOOT: float = 0.3048
FEET_PER_METER: float = 1.0 / METERS_PER_FOOT
LB_PER_FT2_PER_KG_M2: float = 0.2048161436
BTU_PER_LB_PER_KJ_KG: float = 0.4299226139
M_PER_S_PER_FT_PER_MIN: float = METERS_PER_FOOT / 60.0
FT_PER_MIN_PER_M_PER_S: float = 60.0 / METERS_PER_FOOT
KW_M2_PER_BTU_FT2_MIN: float = 0.18927508
KG_M3_PER_LB_FT3: float = 16.01846337

# Rothermel (1972) fixed wood-fuel particle constants
PARTICLE_DENSITY_LB_FT3: float = 32.0
TOTAL_MINERAL_CONTENT: float = 0.0555
EFFECTIVE_MINERAL_CONTENT: float = 0.010
MINERAL_DAMPING_ETA_S: float = min(1.0, 0.174 * (EFFECTIVE_MINERAL_CONTENT**-0.19))

# Midflame wind adjustment factor (10m open wind -> sheltered surface midflame wind)
MIDFLAME_WIND_ADJUSTMENT: float = 0.40

CALIBRATION_NOTE = (
    "Reference Rothermel (1972) surface fire spread model using Anderson (1982) NFFL "
    "fuel-model presets and 0.40 midflame wind adjustment. Capstone prototype baseline; "
    "site-specific calibration is required prior to any operational field deployment."
)


@dataclass(frozen=True)
class FuelModelPreset:
    """Explicitly documented surface fuel-model parameters (SI units)."""

    name: str
    fuel_load_kg_m2: float  # Oven-dry fine fuel load w0
    sav_ratio_per_m: float  # Surface-area-to-volume ratio sigma
    fuel_bed_depth_m: float  # Fuel bed depth delta
    heat_content_kj_kg: float  # Low heat content h
    moisture_of_extinction_frac: float  # Dead fuel moisture of extinction Mx


# Standard Anderson (1982) NFFL-aligned reference presets
FUEL_PRESETS: dict[str, FuelModelPreset] = {
    "short grass": FuelModelPreset(
        name="Short Grass (NFFL Model 1)",
        fuel_load_kg_m2=0.166,  # ~0.034 lb/ft^2 (0.74 tons/acre)
        sav_ratio_per_m=11483.0,  # 3500 ft^-1
        fuel_bed_depth_m=0.305,  # 1.0 ft
        heat_content_kj_kg=18608.0,  # 8000 BTU/lb
        moisture_of_extinction_frac=0.12,
    ),
    "timber litter": FuelModelPreset(
        name="Timber Litter (NFFL Model 8)",
        fuel_load_kg_m2=0.337,  # ~0.069 lb/ft^2 (1.5 tons/acre 1-hr)
        sav_ratio_per_m=6562.0,  # 2000 ft^-1
        fuel_bed_depth_m=0.061,  # 0.2 ft
        heat_content_kj_kg=18608.0,  # 8000 BTU/lb
        moisture_of_extinction_frac=0.30,
    ),
    "dry dense brush": FuelModelPreset(
        name="Dry Dense Brush / Chaparral (NFFL Model 4)",
        fuel_load_kg_m2=1.123,  # ~0.230 lb/ft^2 (5.01 tons/acre 1-hr)
        sav_ratio_per_m=6562.0,  # 2000 ft^-1
        fuel_bed_depth_m=1.829,  # 6.0 ft
        heat_content_kj_kg=18608.0,  # 8000 BTU/lb
        moisture_of_extinction_frac=0.20,
    ),
    "chaparral": FuelModelPreset(
        name="Dry Dense Brush / Chaparral (NFFL Model 4)",
        fuel_load_kg_m2=1.123,
        sav_ratio_per_m=6562.0,
        fuel_bed_depth_m=1.829,
        heat_content_kj_kg=18608.0,
        moisture_of_extinction_frac=0.20,
    ),
}


@dataclass(frozen=True)
class RothermelResult:
    """Outputs of a single Rothermel (1972) simulation step."""

    ros_m_per_s: float
    projected_radius_m: float
    projected_area_m2: float
    predicted_geojson: GeoJSONPolygonFeature
    metadata: RothermelMetadata


def resolve_fuel_preset(fuel_type: str) -> FuelModelPreset:
    """Map telemetry fuel_type string to a documented fuel preset (defaulting to Brush)."""
    key = " ".join(fuel_type.strip().lower().split())
    if key in FUEL_PRESETS:
        return FUEL_PRESETS[key]
    if "grass" in key:
        return FUEL_PRESETS["short grass"]
    if "timber" in key or "forest" in key or "pine" in key:
        return FUEL_PRESETS["timber litter"]
    return FUEL_PRESETS["dry dense brush"]


def estimate_dead_fuel_moisture(relative_humidity_pct: float) -> float:
    """Estimate dead fine-fuel moisture fraction from relative humidity when direct data absent."""
    # Bounded linear EMC-style approximation: RH 18% -> ~0.060 (6%), RH 50% -> ~0.130 (13%).
    estimated = 0.02 + 0.0022 * relative_humidity_pct
    return max(0.02, min(0.40, estimated))


def build_elliptical_perimeter_geojson(
    *,
    center_lat: float,
    center_lon: float,
    semi_major_m: float,
    semi_minor_m: float,
    downwind_shift_m: float,
    direction_deg: float,
    properties: dict[str, object],
    num_vertices: int = 36,
) -> GeoJSONPolygonFeature:
    """Generate a closed RFC 7946 GeoJSON Polygon Feature biased along wind direction."""
    theta_dir = math.radians(direction_deg)
    # Unit vector along downwind axis (dx=East, dy=North) and perpendicular flank axis
    ux = math.sin(theta_dir)
    uy = math.cos(theta_dir)
    px = math.cos(theta_dir)
    py = -math.sin(theta_dir)

    meters_per_deg_lat = 111_320.0
    cos_lat = max(0.05, math.cos(math.radians(center_lat)))
    meters_per_deg_lon = 111_320.0 * cos_lat

    ring: list[list[float]] = []
    for idx in range(num_vertices):
        angle = 2.0 * math.pi * idx / num_vertices
        along = downwind_shift_m + semi_major_m * math.cos(angle)
        across = semi_minor_m * math.sin(angle)
        east_m = along * ux + across * px
        north_m = along * uy + across * py
        lat = center_lat + (north_m / meters_per_deg_lat)
        lon = center_lon + (east_m / meters_per_deg_lon)
        ring.append([round(lon, 6), round(lat, 6)])

    # Close polygon ring per RFC 7946
    ring.append(list(ring[0]))

    return GeoJSONPolygonFeature(
        type="Feature",
        geometry=GeoJSONPolygonGeometry(type="Polygon", coordinates=[ring]),
        properties=properties,
    )


def compute_rothermel_spread(
    *,
    telemetry: WildfireTelemetry,
    delta_t_seconds: int,
    event_id: str,
    slope_deg_override: float | None = None,
    fuel_moisture_pct_override: float | None = None,
    baseline_radius_m: float | None = None,
) -> RothermelResult:
    """Execute Rothermel (1972) surface fire ROS and elliptical downwind perimeter projection."""
    preset = resolve_fuel_preset(telemetry.fuel_type)
    slope_deg = telemetry.slope_deg if slope_deg_override is None else slope_deg_override
    dead_moisture = (
        fuel_moisture_pct_override / 100.0
        if fuel_moisture_pct_override is not None
        else estimate_dead_fuel_moisture(telemetry.relative_humidity_pct)
    )

    # Convert SI fuel parameters to Rothermel's published English units (lb, ft, BTU, min)
    w0 = preset.fuel_load_kg_m2 * LB_PER_FT2_PER_KG_M2
    sigma = preset.sav_ratio_per_m * METERS_PER_FOOT
    delta = preset.fuel_bed_depth_m * FEET_PER_METER
    heat_btu_lb = preset.heat_content_kj_kg * BTU_PER_LB_PER_KJ_KG
    mx = preset.moisture_of_extinction_frac

    wn = w0 * (1.0 - TOTAL_MINERAL_CONTENT)
    rho_b = w0 / delta
    beta = rho_b / PARTICLE_DENSITY_LB_FT3
    beta_op = 3.348 * (sigma**-0.8189)
    beta_ratio = beta / beta_op

    # Moisture damping coefficient eta_M
    r_m = min(1.0, dead_moisture / mx)
    eta_m = max(0.0, 1.0 - 2.59 * r_m + 5.11 * (r_m**2) - 3.52 * (r_m**3))

    # Reaction intensity I_R (BTU / (ft^2 * min))
    gamma_max = (sigma**1.5) / (495.0 + 0.0594 * (sigma**1.5))
    exponent_a = 133.0 * (sigma**-0.7913)
    gamma_prime = gamma_max * (beta_ratio**exponent_a) * math.exp(exponent_a * (1.0 - beta_ratio))
    i_r_btu = gamma_prime * wn * heat_btu_lb * eta_m * MINERAL_DAMPING_ETA_S

    # Propagating flux ratio xi
    xi = math.exp((0.792 + 0.681 * math.sqrt(sigma)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)

    # Wind factor phi_w using adjusted midflame wind speed
    wind_10m_m_s = telemetry.wind_vector.speed_kmh / 3.6
    midflame_wind_m_s = wind_10m_m_s * MIDFLAME_WIND_ADJUSTMENT
    u_ft_min = midflame_wind_m_s * FT_PER_MIN_PER_M_PER_S

    coeff_c = 7.47 * math.exp(-0.133 * (sigma**0.55))
    coeff_b = 0.02526 * (sigma**0.54)
    coeff_e = 0.715 * math.exp(-3.59e-4 * sigma)
    phi_w = coeff_c * (u_ft_min**coeff_b) * (beta_ratio**-coeff_e) if u_ft_min > 0.0 else 0.0

    # Slope factor phi_s
    tan_slope = math.tan(math.radians(slope_deg))
    phi_s = 5.275 * (beta**-0.3) * (tan_slope**2)

    # Effective heating number epsilon and heat of preignition Q_ig (BTU/lb)
    epsilon = math.exp(-138.0 / sigma)
    q_ig_btu = 250.0 + 1116.0 * dead_moisture

    # Rate of Spread (ft/min -> m/s)
    denominator = rho_b * epsilon * q_ig_btu
    ros_ft_min = (i_r_btu * xi * (1.0 + phi_w + phi_s)) / denominator if denominator > 0.0 else 0.0
    ros_m_per_s = max(0.0, ros_ft_min * M_PER_S_PER_FT_PER_MIN)

    # Elliptical downwind perimeter projection over delta_t_seconds
    r0 = baseline_radius_m if baseline_radius_m is not None else telemetry.perimeter_radius_m
    head_spread_m = ros_m_per_s * float(delta_t_seconds)
    back_spread_m = 0.15 * head_spread_m

    # Anderson (1983) / Alexander (1985) wind-driven length-to-breadth elongation ratio
    lb_ratio = min(8.0, 1.0 + 0.25 * midflame_wind_m_s)
    semi_major_m = r0 + 0.5 * (head_spread_m + back_spread_m)
    semi_minor_m = r0 + 0.5 * (head_spread_m + back_spread_m) / lb_ratio
    downwind_shift_m = 0.5 * (head_spread_m - back_spread_m)

    projected_area_m2 = math.pi * semi_major_m * semi_minor_m
    projected_radius_m = math.sqrt(semi_major_m * semi_minor_m)

    predicted_geojson = build_elliptical_perimeter_geojson(
        center_lat=telemetry.coordinates.lat,
        center_lon=telemetry.coordinates.lon,
        semi_major_m=semi_major_m,
        semi_minor_m=semi_minor_m,
        downwind_shift_m=downwind_shift_m,
        direction_deg=telemetry.wind_vector.direction_deg,
        properties={
            "event_id": event_id,
            "perimeter_type": "predicted_sim1",
            "delta_t_seconds": delta_t_seconds,
            "ros_m_per_s": round(ros_m_per_s, 4),
            "semi_major_m": round(semi_major_m, 2),
            "semi_minor_m": round(semi_minor_m, 2),
            "projected_radius_m": round(projected_radius_m, 2),
            "wind_direction_deg": telemetry.wind_vector.direction_deg,
        },
    )

    metadata = RothermelMetadata(
        fuel_model_name=preset.name,
        fuel_load_kg_m2=preset.fuel_load_kg_m2,
        sav_ratio_per_m=preset.sav_ratio_per_m,
        fuel_bed_depth_m=preset.fuel_bed_depth_m,
        heat_content_kj_kg=preset.heat_content_kj_kg,
        moisture_of_extinction_frac=preset.moisture_of_extinction_frac,
        dead_fuel_moisture_frac=round(dead_moisture, 4),
        midflame_wind_m_per_s=round(midflame_wind_m_s, 3),
        slope_deg=round(slope_deg, 2),
        reaction_intensity_kw_m2=round(i_r_btu * KW_M2_PER_BTU_FT2_MIN, 2),
        propagating_flux_ratio=round(xi, 5),
        wind_factor_phi_w=round(phi_w, 4),
        slope_factor_phi_s=round(phi_s, 4),
        bulk_density_kg_m3=round(rho_b * KG_M3_PER_LB_FT3, 4),
        effective_heating_number=round(epsilon, 5),
        heat_of_preignition_kj_kg=round(q_ig_btu / BTU_PER_LB_PER_KJ_KG, 2),
        calibration_note=CALIBRATION_NOTE,
    )

    return RothermelResult(
        ros_m_per_s=round(ros_m_per_s, 4),
        projected_radius_m=round(projected_radius_m, 2),
        projected_area_m2=round(projected_area_m2, 2),
        predicted_geojson=predicted_geojson,
        metadata=metadata,
    )
