"""Reconstruct the bare-MoSe2 continuous-wave reference in Liu et al., Note S1."""

import csv
from pathlib import Path

import numpy as np


def analyze_cw(data_dir):
    """Convert digitized A-exciton shifts to rises relative to the zero-power point.

    In the O'Donnell–Chen relation, E(T) = E(0 K) - 2*S*phonon_eV*n(T)
    with n(T) = 1/expm1(phonon_eV/(k_B*T)). Baseline subtraction cancels
    the absolute zero-K gap, which can differ between optical and EELS samples.
    """
    path = Path(data_dir) / "figure-s10-cw-mose2-eels.csv"
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 3 or any(
        row["irradiation_mode"] != "continuous wave"
        or "bare suspended monolayer MoSe2" not in row["sample"]
        for row in rows
    ):
        raise ValueError(f"{path.name} must describe the bare-MoSe2 CW power series.")

    rows.sort(key=lambda row: float(row["reported_laser_power_mW"]))
    power = np.array([float(row["reported_laser_power_mW"]) for row in rows])
    energy = np.array([float(row["approx_exciton_A_peak_eV"]) for row in rows])
    mount = np.array([float(row["mount_temperature_K"]) for row in rows])
    if (
        not np.isfinite([power, energy, mount]).all()
        or power[0] != 0
        or np.any(np.diff(power) <= 0)
        or not np.all(mount == mount[0])
        or mount[0] <= 0
    ):
        raise ValueError("CW reference needs one mount temperature and unique powers starting at zero.")

    # Parameters for exfoliated monolayer MoSe2, restated by Choi et al.
    # Use their quoted A-exciton values from Tongay, not Choi's thin-film fit.
    coupling = 1.93
    phonon_eV = 0.0116
    kB_eV_per_K = 8.617333262145e-5
    n_mount = 1 / np.expm1(phonon_eV / (kB_eV_per_K * mount[0]))
    occupation = n_mount + (energy[0] - energy) / (2 * coupling * phonon_eV)
    if np.any(occupation <= 0):
        raise ValueError("An exciton shift is outside the optical thermometer's physical domain.")
    temperature = phonon_eV / (kB_eV_per_K * np.log1p(1 / occupation))
    rise = temperature - mount
    thermal_slope = float(power @ rise / (power @ power))
    energy_slope = float(np.polyfit(power, energy, 1)[0])
    free_slope, free_intercept = np.polyfit(power, rise, 1)
    published_slope = 17.0
    points = [
        {
            "reported_power_mW": float(p),
            "digitized_exciton_A_eV": float(e),
            "inferred_bare_cw_temperature_K": float(t),
            "inferred_rise_K": float(delta),
            "linear_fit_rise_K": float(thermal_slope * p),
            "fit_residual_K": float(delta - thermal_slope * p),
        }
        for p, e, t, delta in zip(power, energy, temperature, rise)
    ]
    return {
        "mount_temperature_K": float(mount[0]),
        "published_slope_K_per_mW": published_slope,
        "fitted_slope_K_per_mW": thermal_slope,
        "difference_from_published_pct": 100 * (thermal_slope / published_slope - 1),
        "free_intercept_slope_K_per_mW": float(free_slope),
        "free_intercept_rise_K": float(free_intercept),
        "energy_slope_meV_per_mW": 1000 * energy_slope,
        "zero_power_energy_eV": float(energy[0]),
        "electron_phonon_coupling": coupling,
        "phonon_energy_eV": phonon_eV,
        "source": "Liu et al., Note S1 and Fig. S10, https://doi.org/10.1021/acsnano.1c00571.s001",
        "optical_calibration": (
            "Tongay et al., https://doi.org/10.1021/nl302584w; "
            "parameters restated in Choi et al., https://doi.org/10.1186/s11671-017-2266-7"
        ),
        "fit": "Unweighted least squares through zero rise over all supplied CW powers.",
        "points": points,
    }


def write_cw_outputs(result, out_dir):
    """Write the thermometer reconstruction and comparison plot under out_dir."""
    from matplotlib.figure import Figure

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    points = result["points"]
    with (out_dir / "cw_reference.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)

    power = [row["reported_power_mW"] for row in points]
    span = np.array([0, max(power)])
    figure = Figure(figsize=(7.6, 4.7), constrained_layout=True)
    ax = figure.subplots()
    ax.scatter(power, [row["inferred_rise_K"] for row in points], color="#184a61",
               zorder=3, label="Digitized A-exciton shifts, optically calibrated")
    fitted = result["fitted_slope_K_per_mW"]
    published = result["published_slope_K_per_mW"]
    ax.plot(span, fitted * span, color="#187866", label=f"Fit through zero rise · {fitted:.2f} K/mW")
    ax.plot(span, published * span, "--", color="#a65323",
            label=f"Paper's approximate slope · {published:g} K/mW")
    ax.set(title="Bare monolayer MoSe₂ under continuous illumination",
           xlabel="Reported CW power (mW)",
           ylabel=f"Rise above the {result['mount_temperature_K']:g} K mount (K)")
    ax.grid(alpha=0.16)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    figure.savefig(out_dir / "cw_reference.png", dpi=170)
