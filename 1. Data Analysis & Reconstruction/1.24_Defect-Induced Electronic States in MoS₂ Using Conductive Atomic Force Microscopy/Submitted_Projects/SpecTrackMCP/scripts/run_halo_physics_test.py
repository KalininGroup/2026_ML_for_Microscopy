"""Cycle 13A: Closed-Loop Valency MCP Hypothesis Test — Bias-Dependent Electronic Halo & Screening Length.

Directly tests the literature prediction retrieved live by Valency MCP:
  "Defects, band bending and ionization rings in MoS2" (DOI: 10.1088/1361-648X/ac4f1d)
which predicts that charged defects in MoS2 exhibit bias-dependent lateral band-bending /
electronic depletion halos r_elec(V) governed by 2D Thomas-Fermi screening length lambda_scr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.detect_track import discover_and_segment_defects
from spectrotrack.drift import build_aligned_cube, estimate_drift_multichannel_posegraph
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.preprocess import masked_row_destripe, preprocess_all_frames


def _exp_decay(r, a, lam, c):
    return a * np.exp(-r / np.maximum(lam, 0.05)) + c


def analyze_halo_physics(dataset_name: str, sweep_dir: str) -> dict:
    frames, _ = load_ibw_dataset(ROOT / "data" / "raw" / dataset_name, sweep_direction=sweep_dir)
    proc, rail_a, noise_a, asinh_a = preprocess_all_frames(frames)
    shifts, _ = estimate_drift_multichannel_posegraph(proc, asinh_scale_a=asinh_a)
    cube = build_aligned_cube(proc, shifts, dataset_name, "MoS2", sweep_dir, asinh_a, rail_a, noise_a)
    defects, _, _, _ = discover_and_segment_defects(cube)

    h, w = cube.current_trace.shape[1:]
    yy, xx = np.mgrid[:h, :w]

    out = {"dataset": dataset_name, "scan_size_nm": cube.scan_size_nm, "defects": {}}
    for d in defects:
        tdf = d.tracking_table
        active = tdf[(tdf["reliability_flag"] == "RELIABLE") & tdf["r_elec_nm"].notna()].copy()
        per_bias = active.groupby("bias_v")["r_elec_nm"].mean().reset_index().sort_values("bias_v")

        # Fit linear bias-dependence dr_elec / dV over active positive bias window
        pos = per_bias[per_bias["bias_v"] >= 0.5]
        if len(pos) >= 3:
            slope, intercept = np.polyfit(pos["bias_v"].values, pos["r_elec_nm"].values, 1)
            corr = float(np.corrcoef(pos["bias_v"].values, pos["r_elec_nm"].values)[0, 1]) if np.std(pos["r_elec_nm"].values) > 0 else 0.0
        else:
            slope, intercept, corr = 0.0, float(d.radius_nm), 0.0

        # Radial excess-current decay profile at high active bias (V ~ +1.6 V) to extract 2D screening length lambda_scr!
        idx_hi = int(np.argmin(np.abs(cube.biases_v - 1.6)))
        c_avg = 0.5 * (cube.current_trace[idx_hi] + cube.current_retrace[idx_hi])
        c_ds = c_avg if cube.scan_size_nm <= 15.0 else masked_row_destripe(c_avg, valid_mask=cube.valid_fov_mask)
        bg_val = float(np.median(c_ds[d.annulus_mask]))
        excess = np.abs(c_ds - bg_val)

        cy, cx = d.centroid_yx_px
        dist_nm = np.hypot(yy - cy, xx - cx) * cube.pixel_size_nm
        r_max = min(cube.scan_size_nm * 0.25, max(d.radius_nm * 3.0, 5.0))
        bins = np.linspace(0.0, r_max, 24)
        r_centers, prof_vals = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            ring = (dist_nm >= b0) & (dist_nm < b1) & cube.valid_fov_mask
            if np.sum(ring) >= 5:
                r_centers.append(0.5 * (b0 + b1))
                prof_vals.append(float(np.median(excess[ring])) * 1e9)

        r_arr = np.asarray(r_centers)
        p_arr = np.asarray(prof_vals)
        lam_scr = np.nan
        lam_err = np.nan
        fit_curve = []
        if r_arr.size >= 5:
            try:
                p0 = [float(p_arr[0] - p_arr[-1]), float(d.radius_nm * 0.6), float(p_arr[-1])]
                popt, pcov = curve_fit(_exp_decay, r_arr, p_arr, p0=p0, bounds=([0.0, 0.1, -10.0], [100.0, 25.0, 10.0]), maxfev=4000)
                lam_scr = float(popt[1])
                lam_err = float(np.sqrt(np.diag(pcov))[1])
                fit_curve = _exp_decay(r_arr, *popt).tolist()
            except Exception:
                pass

        out["defects"][d.defect_id] = {
            "biases_v": per_bias["bias_v"].round(3).tolist(),
            "r_elec_nm": per_bias["r_elec_nm"].round(3).tolist(),
            "dr_dV_nm_per_V": round(float(slope), 3),
            "bias_radius_corr": round(corr, 3),
            "screening_length_nm": round(lam_scr, 3) if np.isfinite(lam_scr) else None,
            "screening_length_err_nm": round(lam_err, 3) if np.isfinite(lam_err) else None,
            "radial_r_nm": r_arr.round(3).tolist(),
            "radial_excess_nA": p_arr.round(4).tolist(),
            "radial_fit_nA": [round(x, 4) for x in fit_curve],
        }
    return out


def main():
    res_ds1 = analyze_halo_physics("Dataset 1", "pos_to_neg")
    res_ds3 = analyze_halo_physics("Dataset 3", "pos_to_neg")

    summary = {
        "valency_literature_hypothesis": {
            "paper": "Defects, band bending and ionization rings in MoS2",
            "doi": "10.1088/1361-648X/ac4f1d",
            "prediction": "Charged point defects in 2D MoS2 induce radially decaying band-bending halos with effective screening length lambda_scr ~ 1–5 nm and bias-dependent apparent radius r_elec(V).",
        },
        "Dataset 1": res_ds1,
        "Dataset 3": res_ds3,
    }
    out_dir = ROOT / "outputs" / "real_run"
    (out_dir / "halo_screening_physics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Publication Figure 8: Closed-loop Valency Hypothesis Test
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Bias-dependent electronic halo radius r_elec(V)
    ax = axes[0]
    styles = [("Dataset 1", "D1", "#1f77b4", "o-"), ("Dataset 1", "D2", "#ff7f0e", "s-"), ("Dataset 3", "D1", "#2ca02c", "^-")]
    for ds_name, did, col, sty in styles:
        dinfo = summary[ds_name]["defects"].get(did)
        if not dinfo:
            continue
        ax.plot(
            dinfo["biases_v"],
            dinfo["r_elec_nm"],
            sty,
            color=col,
            lw=2.0,
            ms=5,
            label=f"{ds_name}:{did} (dr/dV = {dinfo['dr_dV_nm_per_V']:+.2f} nm/V)",
        )
    ax.set_xlabel("Applied Sample Bias (V)")
    ax.set_ylabel("Electronic Halo Radius r_elec (nm)")
    ax.set_title("Valency Hypothesis Test: Bias-Dependent Halo r_elec(V)")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel B: Radial screening decay fit Delta|I|(r) -> lambda_scr (nm)
    ax = axes[1]
    for ds_name, did, col, _ in styles:
        dinfo = summary[ds_name]["defects"].get(did)
        if not dinfo or not dinfo["radial_r_nm"]:
            continue
        r = np.array(dinfo["radial_r_nm"])
        y = np.array(dinfo["radial_excess_nA"])
        yn = y / max(float(np.max(y)), 1e-6)
        lam = dinfo["screening_length_nm"]
        lbl = f"{ds_name}:{did} (λ_scr = {lam:.2f} nm)" if lam else f"{ds_name}:{did}"
        ax.scatter(r, yn, color=col, s=28, alpha=0.8)
        if dinfo["radial_fit_nA"]:
            yf = np.array(dinfo["radial_fit_nA"]) / max(float(np.max(y)), 1e-6)
            ax.plot(r, yf, "-", color=col, lw=2.0, label=lbl)
    ax.set_xlabel("Radial Distance from Defect Core r (nm)")
    ax.set_ylabel("Normalized Excess Current |ΔI(r)| / |ΔI(0)|")
    ax.set_title("2D Band-Bending Screening Decay (Ref: 10.1088/1361-648X/ac4f1d)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig8_valency_halo_hypothesis_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== Closed-Loop Valency Halo Physics Results ===")
    for ds_name in ("Dataset 1", "Dataset 3"):
        for did, dinfo in summary[ds_name]["defects"].items():
            print(f"  {ds_name}:{did} -> lambda_scr = {dinfo['screening_length_nm']} ± {dinfo['screening_length_err_nm']} nm | dr/dV = {dinfo['dr_dV_nm_per_V']} nm/V (r={dinfo['bias_radius_corr']})")


if __name__ == "__main__":
    main()
