"""Frozen, one-factor and paired plausibility study for the 10 ms rise slope."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from heat2 import Radial, SIGMA, T0

HERE = Path(__file__).resolve().parent
PULSE_W, POWER = 0.010, 0.0092


def pulse_slope(**kwargs):
    c = Radial(**kwargs).solve(power=POWER, width=PULSE_W, t_end=PULSE_W, dt=PULSE_W)
    return float((c[-1, 1] - T0) / (POWER * 1e3))


def nonlinear_radiation_slope(emissivity=0.18, absorb=0.06):
    m = Radial(emissivity=emissivity, absorb=absorb)
    src = m.q * POWER * m.absorb
    diag = m.diagK - m.hrad - m.hgas

    def rhs(_t, rise):
        flow = diag * rise
        flow[:-1] += m.offK * rise[1:]
        flow[1:] += m.offK * rise[:-1]
        rad = 2 * emissivity * SIGMA * m.area * ((T0 + rise) ** 4 - T0**4)
        return (src - flow - rad) / m.C

    sol = solve_ivp(rhs, (0.0, PULSE_W), np.zeros(m.n), method="BDF",
                    t_eval=[PULSE_W], max_step=PULSE_W / 200,
                    rtol=2e-7, atol=1e-8)
    if not sol.success:
        raise RuntimeError(sol.message)
    rise = sol.y[:, -1]
    mean = np.average(rise[m.hole], weights=m.area[m.hole])
    return float(mean / (POWER * 1e3))


def main():
    target = 16.85656713270249  # O'Donnell-Chen inversion of starter S10 EELS data
    baseline = pulse_slope(absorb=0.06, ka=30, ks=6, spot_scale=1,
                           emissivity=0.18, gas=0, support_factor=1)
    one_factor = {
        "absorbed fraction (3–12%)": [pulse_slope(absorb=x) for x in (0.03, 0.12)],
        "MoSe2 conductivity (15–60 W/mK)": [pulse_slope(ka=x) for x in (60, 15)],
        "SiN conductivity (2–15 W/mK)": [pulse_slope(ks=x) for x in (15, 2)],
        "spot axes are radii vs diameters": [pulse_slope(spot_scale=1), pulse_slope(spot_scale=0.5)],
        "support-coupling proxy (0.1–1)": [pulse_slope(support_factor=x) for x in (1, 0.1)],
        "emissivity (0.02–0.35, linearized)": [pulse_slope(emissivity=x) for x in (0.02, 0.35)],
        "gas h (0–100 W/m²K)": [pulse_slope(gas=x) for x in (0, 100)],
    }
    pairs = {
        "low absorption + high film k": pulse_slope(absorb=0.03, ka=60),
        "low absorption + high SiN k": pulse_slope(absorb=0.03, ks=15),
        "low absorption + diameter interpretation": pulse_slope(absorb=0.03, spot_scale=0.5),
        "low absorption + high film k + high SiN k": pulse_slope(absorb=0.03, ka=60, ks=15),
        "1% effective absorption (outside stated 3–12%)": pulse_slope(absorb=0.01),
        "nonlinear radiation, emissivity 0.18": nonlinear_radiation_slope(),
    }
    summary = {
        "headline": "simulation; 10 ms end-of-pulse rise divided by incident mW",
        "baseline_K_per_mW": baseline,
        "published_CW_comparison_K_per_mW": target,
        "published_point_conditions": "77 K mount; continuous wave; bare suspended monolayer MoSe2 on holey SiNx",
        "challenge_geometry": "S2-c is WSex-coated MoSe2 on 200 nm holey SiNx; 2.5 um holes, 4.5 um pitch, 0.5 mm square window; 9.2 mW and 10 ms",
        "comparable_geometry_but_not_same_film": True,
        "one_factor_K_per_mW": one_factor,
        "paired_K_per_mW": pairs,
        "classification": {
            "within_stated_ranges_alone": "none reaches within 20% of the published 16.86 K/mW point",
            "within_stated_ranges_in_pairs": "none of the tested pairs reaches within 20%; even the low-absorption/high-k triple remains above the point",
            "outside_stated_range_alone": "reducing effective absorbed fraction to 1% gives a close match, but inputs imply 3–12% delivered-and-absorbed",
            "cannot_close_alone_in_tested_ranges": ["spot convention", "support coupling", "emissivity/radiation", "gas h"],
        },
        "support_limit": "support_factor scales SiN lateral conductance and is only a sensitivity proxy; a true film–SiN boundary resistance needs two temperature fields",
    }
    (HERE / "sensitivity.json").write_text(json.dumps(summary, indent=2))

    names = list(one_factor)
    vals = [one_factor[k] for k in names]
    fig, ax = plt.subplots(figsize=(11, 6.4))
    y = np.arange(len(names))[::-1]
    for yi, (lo, hi) in zip(y, vals):
        ax.plot([min(lo, hi), max(lo, hi)], [yi, yi], color="#4678a8", lw=5, solid_capstyle="round")
        ax.scatter([lo, hi], [yi, yi], color="#174e7a", s=30, zorder=3)
    pair_names = list(pairs)
    py = -np.arange(1, len(pair_names) + 1)
    for yi, name in zip(py, pair_names):
        color = "#d8782d" if "outside" not in name and "nonlinear" not in name else "#718096"
        ax.scatter(pairs[name], yi, color=color, s=48, marker="D", zorder=3)
    ax.axvline(target, color="#b3262e", ls="--", lw=2, label=f"published CW comparison: {target:.2f} K/mW")
    ax.axvspan(target * .8, target * 1.2, color="#b3262e", alpha=.08, label="±20% comparison band")
    ax.axhline(-0.5, color="#aaa", lw=.8)
    ax.set_yticks(list(y) + list(py), names + pair_names)
    ax.set_xscale("log")
    ax.set_xlim(10, 500)
    ax.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax.set_xlabel("simulation rise per incident mW (K/mW)")
    ax.set_title(f"Simulation: tested assumptions do not explain the {target:.1f} K/mW CW point alone")
    ax.grid(axis="x", alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "sensitivity.png", dpi=180)
    print(json.dumps({"baseline_K_per_mW": baseline, "published_K_per_mW": target,
                      "one_factor": one_factor, "paired": pairs}, indent=2))


if __name__ == "__main__":
    main()
