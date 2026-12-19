"""One-temperature disk under a centered, rectangular laser pulse (SI units internally)."""

import csv
from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path

import numpy as np


def gaussian_overlap(radius_um, wx_um, wy_um):
    """Power fraction of a projected elliptical Gaussian inside a circular hole.

    For each angle integrate r exp(-2 q r²) analytically, then integrate
    uniformly in angle. All three lengths must use the same units.
    """
    if not all(math.isfinite(x) and x > 0 for x in (radius_um, wx_um, wy_um)):
        raise ValueError("Beam radii and aperture radius must be positive finite lengths.")
    angle = np.arange(1024) * (2 * np.pi / 1024)
    q = (np.cos(angle) / wx_um) ** 2 + (np.sin(angle) / wy_um) ** 2
    return float(np.mean(-np.expm1(-2 * q * radius_um**2) / q) / (wx_um * wy_um))


@dataclass(frozen=True)
class Exposure:
    overlap: float
    substrate_abs: tuple
    film_abs: float
    width_ms: float
    setting_mW: float


def load_exposures(data):
    with (Path(data) / "published-exposure-metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = {r["record_id"]: r for r in csv.DictReader(f)}
    exposures = {}
    for support, key in [("graphene", "S1-c"), ("mose2", "S2-c")]:
        r = rows[key]
        fraction = gaussian_overlap(float(r["grid_hole_diameter_um"]) / 2,
                                    float(r["reported_spot_a_um"]), float(r["reported_spot_b_um"]))
        lo, hi = [float(r[f"estimated_substrate_absorptance_at_785nm_pct_{edge}"]) / 100
                  for edge in ("low", "high")]
        film = float(r["estimated_initial_precursor_absorptance_at_785nm_pct"]) / 100
        if not (0 <= lo <= hi <= 1 and 0 <= film <= 1):
            raise ValueError(f"Unphysical absorptance for {key}")
        exposures[support] = Exposure(fraction, (lo, (lo+hi)/2, hi), film,
                                      float(r["pulse_width_ms"]), float(r["reported_laser_power_mW"]))
    return exposures


def stack_absorptance(film, substrate):
    return film + (1 - film) * substrate


@dataclass(frozen=True)
class Scenario:
    substrate_abs: float
    conductance_multiplier: float
    tau_us: float
    k_mose2: float
    k_graphene: float
    g_W_K: float
    c_J_K: float
    absorbed_fraction: float
    nominal: bool


def bare_conductance(exposure, cw_slope_K_mW):
    """Nominal reference G from P_abs/deltaT using the bare optical stack."""
    return exposure.overlap * exposure.substrate_abs[1] * 1e-3 / cw_slope_K_mW


def scenarios(support, exposures, config, g_bare):
    """Enumerate a finite sensitivity grid, with matched conditions for both MoSe2 widths."""
    def triple(name):
        values = config[name]
        if len(values) != 3 or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"{name} needs three finite positive entries [low, nominal, high].")
        if values != sorted(values):
            raise ValueError(f"{name} must be in increasing order.")
        return tuple(values)

    exposure = exposures[support]
    tau = triple("response_time_us")
    scale = triple("loaded_conductance_multiplier")
    km = triple("mose2_sheet_k_W_mK")
    kg = triple("graphene_sheet_k_W_mK")
    # MoSe2 uses the bare reference directly. Sheet k impacts only the transfer to graphene.
    if support == "mose2":
        km, kg = (km[1],)*3, (kg[1],)*3
    d_m, d_g = (config[k] * 1e-9 for k in ("mose2_thickness_nm", "graphene_thickness_nm"))
    if not all(math.isfinite(d) and d > 0 for d in (d_m, d_g)):
        raise ValueError("Sheet thicknesses must be finite and positive.")
    groups = (exposure.substrate_abs, scale, tau, km, kg)
    nominal = tuple(g[1] for g in groups)
    for combination in product(*(dict.fromkeys(g) for g in groups)):
        a_sub, g_mult, tau_us, k_m, k_g = combination
        conductance = g_bare
        if support == "graphene":
            # Area-average temperature of a uniformly heated, isothermal-edge disk:
            # R_sheet = 1/(8 pi k t). Same residual rim/support resistance in both cases.
            r_rim = 1/g_bare - 1/(8 * math.pi * k_m * d_m)
            if r_rim < 0:
                raise ValueError("These sheet parameters imply a negative support resistance. "
                                 "Revisit the assumed thickness, conductivity or CW reference.")
            conductance = 1/(r_rim + 1/(8 * math.pi * k_g * d_g))
        conductance *= g_mult
        yield Scenario(a_sub, g_mult, tau_us, k_m, k_g, conductance,
                       conductance * tau_us * 1e-6,
                       exposure.overlap * stack_absorptance(exposure.film_abs, a_sub),
                       combination == nominal)


def temperature_rise(t_ms, width_ms, power_mW, scenario):
    """Closed-form solution relative to the bath; t=0 is laser turn-on."""
    t_ms = np.asarray(t_ms)
    on_time = np.clip(t_ms, 0, width_ms)
    off_time = np.maximum(0, t_ms - width_ms)
    tau_ms = scenario.tau_us * 1e-3
    steady_rise_K = power_mW * 1e-3 * scenario.absorbed_fraction / scenario.g_W_K
    return steady_rise_K * (-np.expm1(-on_time / tau_ms)) * np.exp(-off_time / tau_ms)


def time_grid(width_ms, scenarios_for_support):
    # Log spacing resolves fast turn-on and cooling even when the pulse is long.
    tau_min, tau_max = [fn(s.tau_us for s in scenarios_for_support) * 1e-3 for fn in (min, max)]
    on = np.geomspace(min(width_ms, tau_min) * 1e-4, width_ms, 340)
    after = np.geomspace(tau_min * 1e-4, 8*tau_max, 340)
    return np.unique(np.r_[0.0, on, width_ms, width_ms+after])


def run_case(support, label, power_mW, width_ms, series, baseline_K):
    t = time_grid(width_ms, series)
    traces = np.array([baseline_K + temperature_rise(t, width_ms, power_mW, s) for s in series])
    nominal = [i for i, s in enumerate(series) if s.nominal]
    if len(nominal) != 1:
        raise ValueError(f"Expected one nominal scenario for {support}.")
    center = nominal[0]
    off_idx = np.searchsorted(t, width_ms)
    case = dict(label=label, support=support, time_ms=t, width_ms=width_ms, power_mW=power_mW,
                temp_low_K=traces.min(axis=0), temp_nominal_K=traces[center],
                temp_high_K=traces.max(axis=0))
    summary = dict(substrate=support, power_mW=power_mW, width_ms=width_ms,
                   nominal_absorbed_uW=power_mW*1e3*series[center].absorbed_fraction,
                   nominal_incident_energy_uJ=power_mW*width_ms,
                   nominal_absorbed_energy_uJ=power_mW*width_ms*series[center].absorbed_fraction,
                   end_low_K=traces[:, off_idx].min(), end_nominal_K=traces[center,off_idx],
                   end_high_K=traces[:, off_idx].max())
    return case, summary, traces[:, off_idx]
