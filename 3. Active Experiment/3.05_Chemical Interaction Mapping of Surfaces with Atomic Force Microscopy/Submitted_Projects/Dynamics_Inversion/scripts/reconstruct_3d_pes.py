#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconstruct 3D FM-AFM/STM potential energy surfaces and separate apex vs. bulk interactions.

Offline analytical simulator replay (100% MIT, <20 s on CPU via `make replay`):
    python scripts/reconstruct_3d_pes.py --mode synthetic --out runs/replay

External TipVoxel + experimental CoPc/Au(111) dataset (`make eval`):
    python scripts/reconstruct_3d_pes.py --mode real-copc \
        --hdf5 artifacts/data/CoPc_Current_FrequencyShift_clean.h5 \
        --tipvoxel third_party/TipVoxel \
        --out runs/real_copc
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mic_agent import afm_3_5_adaptive_gp as ag
from mic_agent import afm_3_5_adaptive_physics as ap
from mic_agent import afm_3_5_baseline as base
from mic_agent import afm_3_5_phase2_real as pr
from mic_agent import afm_3_5_phase2_score as sc
from mic_agent import afm_3_5_phase2_stats as st

ZENODO_COPC_SHA256 = "441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398"
CALIBRATED_PI90_SCALE = 1.4963208850078253  # calibrated 90% prediction-interval multiplier
Z_90_BENCHMARK = float(st.Z90)  # shared quantile constant (1.6448536) with benchmark stats
EVAL_GRID_NXY = 31
PLOT_SLICE_Z_A = 0.50


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(1.0, 18.9, EVAL_GRID_NXY)
    ys = np.linspace(1.0, 18.9, EVAL_GRID_NXY)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    qxy = np.column_stack([xg.ravel(), yg.ravel()])
    z_eval = sc.eval_grid()[1]
    return xs, ys, qxy, z_eval


def _run_adaptive_on_twin(
    twin: base.SyntheticAFMTwin,
    strategy: str,
) -> tuple[list[base.ProbeMeasurement], Any]:
    reset = twin.reset(9.95, 9.95, 29.0)

    def measure(batch: list[dict[str, float]]) -> list[base.ProbeMeasurement]:
        return [twin.measure(c["x_a"], c["y_a"], c["z_a"], c["dwell_s"]) for c in batch]

    if strategy == "adaptive_z_physics":
        obs, _eig, recon = ap.execute("adaptive_z_physics", reset, measure)
    elif strategy == "physics_gp_adaptive_z":
        obs, _eig, recon = ag.execute("physics_gp_adaptive_z", reset, measure)
    else:
        raise ValueError(f"Unsupported adaptive strategy: {strategy}")
    return obs, recon


def serialize_uniform_schedule() -> list[dict[str, float]]:
    """Build and validate the 256-step (12.8 s) uniform 4x4 measurement schedule."""
    sites = base.uniform_4x4_sites()
    schedule = base.make_schedule_from_sites(sites, dwell_s=0.05)
    out = [
        {
            "x_a": float(step["x_a"]),
            "y_a": float(step["y_a"]),
            "z_a": float(step["z_a"]),
            "dwell_s": float(step["dwell_s"]),
        }
        for step in schedule
    ]
    if len(out) != 256:
        raise ValueError(f"Expected 256 scheduled measurements, got {len(out)}")
    return out


def _save_summary_figure(
    out_png: Path,
    xs: np.ndarray,
    ys: np.ndarray,
    z_eval: np.ndarray,
    u_apex_true_slice_mev: np.ndarray,
    u_apex_est_slice_mev: np.ndarray,
    truth_fields: dict[str, np.ndarray],
    gp_pred: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    defect_xy: tuple[float, float],
) -> None:
    ny = len(ys)
    ix = int(np.argmin(np.abs(xs - defect_xy[0])))
    iy = int(np.argmin(np.abs(ys - defect_xy[1])))
    flat_idx = ix * ny + iy

    u_tot_true_z = truth_fields["u_total_ev"][flat_idx]
    u_bulk_true_z = truth_fields["u_bulk_ev"][flat_idx]
    u_apex_true_z = truth_fields["u_apex_ev"][flat_idx]
    u_tot_est_z = gp_pred["u_total_ev"][flat_idx]
    u_apex_est_z = gp_pred["u_apex_ev"][flat_idx]
    half_w = Z_90_BENCHMARK * CALIBRATED_PI90_SCALE * gp_pred["sigma_total_ev"][flat_idx]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    im = axes[0].contourf(xs, ys, u_apex_est_slice_mev.T, levels=20, cmap="viridis_r")
    axes[0].contour(xs, ys, u_apex_true_slice_mev.T, levels=6, colors="#FFFFFF", linewidths=0.75, alpha=0.85)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cb.set_label(r"$U_{\mathrm{apex}}$ (meV)", fontsize=8.5)
    axes[0].set_title(
        f"a  Reconstructed apex PES (z = {PLOT_SLICE_Z_A:.2f} Å; white: truth)",
        fontsize=9.1,
        fontweight="bold",
    )
    axes[0].set_xlabel("x (Å)", fontsize=8.5)
    axes[0].set_ylabel("y (Å)", fontsize=8.5)
    axes[0].tick_params(labelsize=7.5)

    axes[1].fill_between(
        z_eval,
        u_tot_est_z - half_w,
        u_tot_est_z + half_w,
        color="#BAE6FD",
        alpha=0.55,
        label=r"$U_{\mathrm{total}}$ 90% PI",
    )
    axes[1].plot(z_eval, u_tot_true_z, color="#0F172A", lw=1.6, label=r"$U_{\mathrm{total}}$ truth")
    axes[1].plot(z_eval, u_bulk_true_z, color="#64748B", lw=1.4, ls="--", label=r"$U_{\mathrm{bulk}}$ vdW")
    axes[1].plot(z_eval, u_apex_true_z, color="#0072B2", lw=1.6, label=r"$U_{\mathrm{apex}}$ truth")
    axes[1].plot(z_eval, u_apex_est_z, color="#009E73", lw=1.5, ls="-.", label=r"$U_{\mathrm{apex}}$ GP est.")
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.1, 29.0)
    axes[1].set_xticks([0.1, 0.5, 1, 3, 8, 29])
    axes[1].set_xticklabels(["0.1", "0.5", "1", "3", "8", "29"])
    axes[1].set_title("b  Apex–bulk separation & 90% PI", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Tip–sample distance z (Å)", fontsize=8.5)
    axes[1].set_ylabel("Potential energy U (eV)", fontsize=8.5)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=6.8, framealpha=0.92)
    axes[1].tick_params(labelsize=7.5)

    labels = [r["label"] for r in rows]
    tot_vals = [r["total_nrmse"] for r in rows]
    apex_vals = [r["apex_nrmse"] for r in rows]
    x_pos = np.arange(len(labels))
    w = 0.36
    axes[2].bar(x_pos - w / 2, tot_vals, width=w, color="#0072B2", label=r"$U_{\mathrm{total}}$ NRMSE")
    axes[2].bar(x_pos + w / 2, apex_vals, width=w, color="#D55E00", label=r"$U_{\mathrm{apex}}$ NRMSE")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(labels, fontsize=7.0, rotation=20, ha="right")
    axes[2].set_ylabel("NRMSE (lower is better)", fontsize=8.5)
    axes[2].set_title("c  12.8 s reconstruction error", fontsize=9.5, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    axes[2].tick_params(labelsize=7.5)

    fig.text(
        0.5,
        0.01,
        "Analytical FM-AFM/STM simulator (MIT) · 256 × 50 ms = 12.8 s budget · U(29 Å) = 0 far-zero gauge",
        ha="center",
        fontsize=7.8,
        color="#475569",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_png, dpi=200, metadata={})
    plt.close(fig)


def _write_dashboard_results_json(out_dir: Path, seed: int, rows: list[dict[str, Any]]) -> Path:
    """Write a Reviewer-Dashboard-compatible results.json so `make dashboard` runs directly on runs/replay."""
    episodes = []
    for r in rows:
        episodes.append({
            "task": "afm_3_5_pes",
            "split": "synthetic_demo",
            "condition": "noisy_fallback",
            "policy": r["display_name"],
            "seed": seed,
            "status": "ok",
            "success": bool(r["total_nrmse"] <= 0.05),
            "metrics": {
                "total_nrmse": r["total_nrmse"],
                "apex_nrmse": r["apex_nrmse"],
                "bulk_nrmse": r["bulk_nrmse"],
                "pll_phase_rms_rad": r["pll_phase_rms_rad"],
                "pi90_total_coverage_all_grid": r["pi90_total_coverage_all_grid"],
                "pi90_total_coverage_interior": r["pi90_total_coverage_interior"],
            },
        })
    payload = {
        "meta": {
            "command": f"python scripts/reconstruct_3d_pes.py --mode synthetic --seed {seed}",
            "disclosure": {
                "afm_3_5_pes": (
                    "Single-surface offline demonstration on the MIT analytical FM-AFM/STM simulator "
                    "(constant synthetic noise fallback; full multi-surface tables are in results/benchmark_summary.json)."
                )
            },
        },
        "episodes": episodes,
    }
    path = out_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_synthetic_demo(
    *,
    seed: int,
    noise_scale: float,
    noise_csv: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = base.make_synthetic_truth(seed)
    xs, ys, qxy, z_eval = _eval_mesh()
    truth_fields = sc.truth_fields(truth)

    rows: list[dict[str, Any]] = []
    saved_fields: dict[str, np.ndarray] = {
        "x_a": xs,
        "y_a": ys,
        "z_a": z_eval,
        "truth_u_total_ev": truth_fields["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        "truth_u_apex_ev": truth_fields["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        "truth_u_bulk_ev": truth_fields["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
    }

    # 1. Baseline uniform grid (without dynamics inversion)
    twin_off = base.SyntheticAFMTwin(
        truth, noise_scale=noise_scale, noise_seed=1000 + seed, noise_csv_path=noise_csv
    )
    _rec_off, _diag_off, scores_off = base.run_synthetic_episode(
        twin_off, "uniform_4x4", correct_dynamics=False, inversion_method="tikhonov"
    )
    rows.append({
        "method": "uniform_no_inversion",
        "display_name": "Uniform (no inv.)",
        "label": "Uniform\n(no inv.)",
        "acquisition_s": 12.8,
        "total_nrmse": float(scores_off["total_nrmse"]),
        "apex_nrmse": float(scores_off["apex_nrmse"]),
        "bulk_nrmse": float(scores_off["bulk_nrmse"]),
        "pll_phase_rms_rad": float(scores_off["mean_phase_residual_rms_rad"]),
        "pi90_total_coverage_all_grid": None,
        "pi90_total_coverage_interior": None,
    })

    # 2. Baseline uniform grid (with dynamics inversion, Tikhonov)
    twin_on = base.SyntheticAFMTwin(
        truth, noise_scale=noise_scale, noise_seed=1000 + seed, noise_csv_path=noise_csv
    )
    rec_on, _diag_on, scores_on = base.run_synthetic_episode(
        twin_on, "uniform_4x4", correct_dynamics=True, inversion_method="tikhonov"
    )
    on_pred = rec_on.predict_potentials(qxy, z_eval)
    saved_fields["uniform_tik_u_total_ev"] = on_pred["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["uniform_tik_u_apex_ev"] = on_pred["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["uniform_tik_u_bulk_ev"] = on_pred["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    rows.append({
        "method": "uniform_4x4_tik",
        "display_name": "Uniform (Tikhonov)",
        "label": "Uniform\n(Tikhonov)",
        "acquisition_s": 12.8,
        "total_nrmse": float(scores_on["total_nrmse"]),
        "apex_nrmse": float(scores_on["apex_nrmse"]),
        "bulk_nrmse": float(scores_on["bulk_nrmse"]),
        "pll_phase_rms_rad": float(scores_on["mean_phase_residual_rms_rad"]),
        "pi90_total_coverage_all_grid": None,
        "pi90_total_coverage_interior": None,
    })

    # 3. Full-depth adaptive XY (preserves far-field z anchoring, adapts laterally)
    twin_c2f = base.SyntheticAFMTwin(
        truth, noise_scale=noise_scale, noise_seed=1000 + seed, noise_csv_path=noise_csv
    )
    rec_c2f, _diag_c2f, scores_c2f = base.run_synthetic_episode(
        twin_c2f, "coarse_to_fine_physics", correct_dynamics=True, inversion_method="tikhonov"
    )
    c2f_pred = rec_c2f.predict_potentials(qxy, z_eval)
    saved_fields["full_depth_adapt_xy_u_total_ev"] = c2f_pred["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["full_depth_adapt_xy_u_apex_ev"] = c2f_pred["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["full_depth_adapt_xy_u_bulk_ev"] = c2f_pred["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    rows.append({
        "method": "coarse_to_fine_physics",
        "display_name": "Full-depth adapt. XY",
        "label": "Full-Z\nadapt. XY",
        "acquisition_s": 12.8,
        "total_nrmse": float(scores_c2f["total_nrmse"]),
        "apex_nrmse": float(scores_c2f["apex_nrmse"]),
        "bulk_nrmse": float(scores_c2f["bulk_nrmse"]),
        "pll_phase_rms_rad": float(scores_c2f["mean_phase_residual_rms_rad"]),
        "pi90_total_coverage_all_grid": None,
        "pi90_total_coverage_interior": None,
    })

    # 4. Adaptive-Z parametric solver
    twin_ap = base.SyntheticAFMTwin(
        truth, noise_scale=noise_scale, noise_seed=1000 + seed, noise_csv_path=noise_csv
    )
    obs_ap, rec_ap = _run_adaptive_on_twin(twin_ap, "adaptive_z_physics")
    ap_pred = rec_ap.predict_potentials(qxy, z_eval)
    ap_obs = rec_ap.predict_observables(qxy, z_eval)
    sc_ap = sc.score_arrays(truth_fields, {**ap_pred, **ap_obs})
    saved_fields["adaptive_physics_u_total_ev"] = ap_pred["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["adaptive_physics_u_apex_ev"] = ap_pred["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["adaptive_physics_u_bulk_ev"] = ap_pred["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    phase_ap = float(np.sqrt(np.mean(np.square([m.phase_error_rad for m in obs_ap[1:]]))))
    rows.append({
        "method": "adaptive_z_physics",
        "display_name": "Adaptive-Z parametric",
        "label": "Adapt.-Z\nparam.",
        "acquisition_s": 12.8,
        "total_nrmse": float(sc_ap["total_nrmse"]),
        "apex_nrmse": float(sc_ap["apex_nrmse"]),
        "bulk_nrmse": float(sc_ap["bulk_nrmse"]),
        "pll_phase_rms_rad": phase_ap,
        "pi90_total_coverage_all_grid": None,
        "pi90_total_coverage_interior": None,
    })

    # 5. Adaptive-Z operator GP with calibrated 90% prediction intervals (shared benchmark coverage routine)
    twin_gp = base.SyntheticAFMTwin(
        truth, noise_scale=noise_scale, noise_seed=1000 + seed, noise_csv_path=noise_csv
    )
    obs_gp, rec_gp = _run_adaptive_on_twin(twin_gp, "physics_gp_adaptive_z")
    gp_pred = rec_gp.predict_potentials(qxy, z_eval)
    gp_obs = rec_gp.predict_observables(qxy, z_eval)
    sc_gp = sc.score_arrays(truth_fields, {**gp_pred, **gp_obs}, interval_scale=CALIBRATED_PI90_SCALE)
    saved_fields["physics_gp_u_total_ev"] = gp_pred["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["physics_gp_u_apex_ev"] = gp_pred["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    saved_fields["physics_gp_u_bulk_ev"] = gp_pred["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))
    half_w_total = Z_90_BENCHMARK * CALIBRATED_PI90_SCALE * gp_pred["sigma_total_ev"]
    saved_fields["physics_gp_pi90_halfwidth_total_ev"] = half_w_total.reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval))

    # Shared benchmark coverage across all 97,061 grid points (z = 29 A zero-width gauge plane counts as uncovered)
    cov_summary = st.coverage_summary(
        truth_fields["u_total_ev"], gp_pred["u_total_ev"], gp_pred["sigma_total_ev"], CALIBRATED_PI90_SCALE
    )
    cov_all_grid = float(cov_summary["coverage"])
    # Separate interior-only coverage (96,100 points, z < 29.0 A) using the identical Z90 constant
    interior = z_eval < 29.0
    valid_int = np.isfinite(gp_pred["sigma_total_ev"][:, interior]) & (gp_pred["sigma_total_ev"][:, interior] > 0.0)
    abs_err_int = np.abs(gp_pred["u_total_ev"][:, interior] - truth_fields["u_total_ev"][:, interior])
    cov_interior = float(np.mean(valid_int & (abs_err_int <= half_w_total[:, interior])))
    phase_gp = float(np.sqrt(np.mean(np.square([m.phase_error_rad for m in obs_gp[1:]]))))
    rows.append({
        "method": "physics_gp_adaptive_z",
        "display_name": "Adaptive-Z operator GP",
        "label": "Adapt.-Z\nop. GP",
        "acquisition_s": 12.8,
        "total_nrmse": float(sc_gp["total_nrmse"]),
        "apex_nrmse": float(sc_gp["apex_nrmse"]),
        "bulk_nrmse": float(sc_gp["bulk_nrmse"]),
        "pll_phase_rms_rad": phase_gp,
        "pi90_total_coverage_all_grid": cov_all_grid,
        "pi90_total_coverage_interior": cov_interior,
    })

    # Evaluate exact z = 0.50 A slice directly for panel (a) so height label is exact
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    _ut_sl, u_apex_true_sl, _ub_sl = truth.potentials_ev(xg, yg, np.full_like(xg, PLOT_SLICE_Z_A), z_far_a=29.0)
    gp_slice = rec_gp.predict_potentials(qxy, np.array([PLOT_SLICE_Z_A], dtype=float))
    u_apex_est_sl = gp_slice["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY)

    npz_path = out_dir / "pes_3d_fields.npz"
    np.savez_compressed(npz_path, **saved_fields)

    fig_path = out_dir / "pes_reconstruction_summary.png"
    _save_summary_figure(
        fig_path,
        xs,
        ys,
        z_eval,
        u_apex_true_sl * 1000.0,
        u_apex_est_sl * 1000.0,
        truth_fields,
        gp_pred,
        rows,
        truth.defect1_xy,
    )
    dash_results_path = _write_dashboard_results_json(out_dir, seed, rows)

    elapsed_s = time.monotonic() - t0
    dyn_total_drop_pct = 100.0 * (1.0 - rows[1]["total_nrmse"] / rows[0]["total_nrmse"])
    summary = {
        "mode": "synthetic",
        "seed": seed,
        "noise_scale": noise_scale,
        "noise_source": str(noise_csv) if noise_csv else "constant_synthetic_fallback",
        "acquisition_budget_s": 12.8,
        "grid_shape": [EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)],
        "plot_slice_z_a": PLOT_SLICE_Z_A,
        "calibrated_pi90_scale": CALIBRATED_PI90_SCALE,
        "pi90_z_quantile": Z_90_BENCHMARK,
        "pi90_coverage_convention": {
            "all_grid_n": int(cov_summary["n_points"]),
            "interior_n": int(np.sum(interior) * EVAL_GRID_NXY * EVAL_GRID_NXY),
            "note": "all_grid includes the z=29.0 A far-zero gauge plane (zero-width, counted uncovered) matching benchmark stats.",
        },
        "dynamics_inversion_total_reduction_pct": round(dyn_total_drop_pct, 2),
        "elapsed_wall_s": round(elapsed_s, 3),
        "outputs": {
            "pes_3d_fields_npz": str(npz_path),
            "summary_figure_png": str(fig_path),
            "dashboard_results_json": str(dash_results_path),
        },
        "methods": [{k: v for k, v in r.items() if k != "label"} for r in rows],
    }
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"3D FM-AFM PES Reconstruction Summary (synthetic seed={seed}, budget=12.8 s, wall={elapsed_s:.2f} s)")
    print("-" * 98)
    print(f"{'Strategy':<24} {'U_total NRMSE':>14} {'U_apex NRMSE':>14} {'U_bulk NRMSE':>14} {'90% PI (all/int)':>20}")
    print("-" * 98)
    for r in rows:
        if r["pi90_total_coverage_all_grid"] is not None:
            cov_str = f"{100.0 * r['pi90_total_coverage_all_grid']:5.1f}% / {100.0 * r['pi90_total_coverage_interior']:5.1f}%"
        else:
            cov_str = "N/A"
        print(
            f"{r['display_name']:<24} {r['total_nrmse']:14.4f} {r['apex_nrmse']:14.4f} "
            f"{r['bulk_nrmse']:14.4f} {cov_str:>20}"
        )
    print("-" * 98)
    print(f"Dynamics inversion total-error reduction: {dyn_total_drop_pct:.2f}%")
    print(f"Saved 3D PES volume (U_total, U_apex, U_bulk, GP 90% PI): {npz_path}")
    print(f"Saved figure, summary, and dashboard results: {fig_path}, {json_path}, {dash_results_path}")
    return summary


_REAL_WORKER_CODE = """
import json, sys
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

src_dir = Path(sys.argv[1]).resolve()
tipvoxel_dir = Path(sys.argv[2]).resolve()
hdf5_path = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(src_dir))
from mic_agent import afm_3_5_phase2_eval as ev


def _as_record(res):
    return res if isinstance(res, Mapping) else asdict(res)


def _clean(raw):
    r = _as_record(raw)
    return {
        'measurement_index': int(r['measurement_index']),
        'time_s': float(r['time_s']),
        'dwell_s': float(r['dwell_s']),
        'command_x_a': float(r['command_x_a']),
        'command_y_a': float(r['command_y_a']),
        'command_z_a': float(r['command_z_a']),
        'frequency_shift_hz': float(r['frequency_shift_hz']),
        'current_na': float(r['current_na']),
        'amplitude_pm': float(r['amplitude_pm']),
        'phase_error_rad': float(r['phase_error_rad']),
    }


req = json.loads(sys.stdin.read())
if req.get('allow_unpinned_stub'):
    import importlib
    prefix = sys.pycache_prefix
    if not sys.flags.dont_write_bytecode or prefix is None or not Path(prefix).is_dir() or any(Path(prefix).iterdir()):
        raise RuntimeError('TipVoxel import requires -B and an empty private pycache_prefix')
    sys.path.insert(0, str(tipvoxel_dir))
    try:
        api = importlib.import_module('TipVoxel_API')
    finally:
        sys.path.remove(str(tipvoxel_dir))
    sim_cls = api.Simulator
else:
    sim_cls = ev.import_tipvoxel_api(tipvoxel_dir)
sim = sim_cls(
    str(hdf5_path),
    quality_factor=3000.0,
    z_settling_tau_s=0.015,
    pll_kp_hz_per_rad=8.0,
    pll_ki_hz_per_rad_s=300.0,
    drift_velocity_a_per_s=(0.0, 0.0, 0.0),
)
mode = req['strategy']
if mode == 'uniform_4x4_tik':
    records = [_clean(sim.reset(9.95, 9.95, 29.0))]
    for step in req['schedule']:
        records.append(_clean(sim.measure(step['x_a'], step['y_a'], step['z_a'], step['dwell_s'])))
elif mode == 'coarse_to_fine_physics':
    from mic_agent import afm_3_5_baseline as base
    records = [_clean(sim.reset(9.95, 9.95, 29.0))]
    s1_sites = base.coarse_stage1_sites()
    s1_sched = base.make_schedule_from_sites(s1_sites, dwell_s=0.05)
    for step in s1_sched:
        records.append(_clean(sim.measure(float(step['x_a']), float(step['y_a']), float(step['z_a']), float(step['dwell_s']))))
    obs_s1 = [base.ProbeMeasurement(**r) for r in records]
    s1_cols = base.deconvolve_sequence_dynamics(obs_s1)
    s2_sites = base.select_coarse_to_fine_stage2_sites(s1_cols, n_select=8)
    s2_sched = base.make_schedule_from_sites(s2_sites, dwell_s=0.05)
    for step in s2_sched:
        records.append(_clean(sim.measure(float(step['x_a']), float(step['y_a']), float(step['z_a']), float(step['dwell_s']))))
else:
    raise ValueError(f'Unknown strategy: {mode}')
print(json.dumps({'records': records}))
"""


def _invoke_tipvoxel_worker(
    *,
    tipvoxel_dir: Path,
    hdf5_path: Path,
    strategy: str,
    schedule: list[dict[str, float]] | None = None,
    allow_unpinned_stub: bool = False,
) -> list[base.ProbeMeasurement]:
    """Run external TipVoxel inside an isolated python -I -B subprocess with an empty private pycache_prefix."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    payload = json.dumps({"strategy": strategy, "schedule": schedule or [], "allow_unpinned_stub": bool(allow_unpinned_stub)})
    with tempfile.TemporaryDirectory(prefix="tipvoxel_iso_") as tmp:
        pyc = Path(tmp) / "pycache"
        mpl = Path(tmp) / "mpl"
        pyc.mkdir()
        mpl.mkdir()
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-X",
                f"pycache_prefix={pyc}",
                "-c",
                _REAL_WORKER_CODE,
                str(src_dir),
                str(tipvoxel_dir),
                str(hdf5_path),
            ],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
    data = json.loads(proc.stdout)
    return [base.ProbeMeasurement(**r) for r in data["records"]]


def run_real_copc_demo(
    *,
    hdf5_path: Path,
    tipvoxel_dir: Path,
    out_dir: Path,
    skip_sha256_check: bool = False,
) -> dict[str, Any]:
    """Run dynamics-aware 3D PES reconstruction and gauge analysis on user-fetched CoPc/Au(111) + TipVoxel.

    Executes BOTH Uniform grid (Tikhonov) and Full-depth adaptive XY inside isolated python -I -B
    subprocesses (preserving the anchor reset observation) and writes reconstructed 3D fields plus
    five sensitivity-only experimental gauges (no experimental energy ground truth).
    """
    if not hdf5_path.exists():
        raise FileNotFoundError(
            f"CoPc HDF5 not found at {hdf5_path}. Fetch it first with: make fetch-eval"
        )
    if not tipvoxel_dir.exists():
        raise FileNotFoundError(
            f"TipVoxel repository not found at {tipvoxel_dir}. Clone yunusedogan/TipVoxel at commit 7e782756."
        )
    actual_sha = _sha256_file(hdf5_path)
    if not skip_sha256_check and actual_sha != ZENODO_COPC_SHA256:
        raise ValueError(
            f"SHA-256 mismatch on {hdf5_path}: got {actual_sha}, expected {ZENODO_COPC_SHA256}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    schedule = serialize_uniform_schedule()

    # 1. Uniform grid (Tikhonov) with anchor reset preserved
    obs_uni = _invoke_tipvoxel_worker(
        tipvoxel_dir=tipvoxel_dir,
        hdf5_path=hdf5_path,
        strategy="uniform_4x4_tik",
        schedule=schedule,
        allow_unpinned_stub=skip_sha256_check,
    )
    deconv_uni = base.deconvolve_sequence_dynamics(obs_uni)
    recon_uni = base.reconstruct_3d_potentials(deconv_uni)
    gauges_uni = pr.gauge_report(obs_uni)

    # 2. Full-depth adaptive XY with anchor reset preserved
    obs_c2f = _invoke_tipvoxel_worker(
        tipvoxel_dir=tipvoxel_dir,
        hdf5_path=hdf5_path,
        strategy="coarse_to_fine_physics",
        allow_unpinned_stub=skip_sha256_check,
    )
    deconv_c2f = base.deconvolve_sequence_dynamics(obs_c2f)
    recon_c2f = base.reconstruct_3d_potentials(deconv_c2f)
    gauges_c2f = pr.gauge_report(obs_c2f)

    xs, ys, qxy, z_eval = _eval_mesh()
    pred_uni = recon_uni.predict_potentials(qxy, z_eval)
    pred_c2f = recon_c2f.predict_potentials(qxy, z_eval)

    npz_path = out_dir / "real_copc_pes_3d.npz"
    np.savez_compressed(
        npz_path,
        x_a=xs,
        y_a=ys,
        z_a=z_eval,
        uniform_tik_u_total_ev=pred_uni["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        uniform_tik_u_apex_ev=pred_uni["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        uniform_tik_u_bulk_ev=pred_uni["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        full_depth_adapt_xy_u_total_ev=pred_c2f["u_total_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        full_depth_adapt_xy_u_apex_ev=pred_c2f["u_apex_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
        full_depth_adapt_xy_u_bulk_ev=pred_c2f["u_bulk_ev"].reshape(EVAL_GRID_NXY, EVAL_GRID_NXY, len(z_eval)),
    )
    summary = {
        "mode": "real-copc",
        "hdf5_sha256": actual_sha,
        "acquisition_budget_s": 12.8,
        "note": "Reconstructs 3D PES and five sensitivity-only gauges on the full user-fetched HDF5 (no experimental energy ground truth; held-out masked-tile df RMSE tables are archived in results/benchmark_summary.json).",
        "strategies": {
            "Uniform grid (Tikhonov)": {
                "n_resets": 1,
                "n_paid_measurements": len(obs_uni) - 1,
                "gauges_sensitivity_only": gauges_uni,
            },
            "Full-depth adaptive XY": {
                "n_resets": 1,
                "n_paid_measurements": len(obs_c2f) - 1,
                "gauges_sensitivity_only": gauges_c2f,
            },
        },
        "outputs": {"pes_3d_fields_npz": str(npz_path)},
    }
    json_path = out_dir / "real_copc_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Real CoPc/Au(111) reconstruction complete (Uniform + Full-depth adaptive XY; "
        f"{len(obs_uni) - 1} paid dwells each, 12.8 s). Saved: {json_path}, {npz_path}"
    )
    return summary


def main() -> int:
    ap_cli = argparse.ArgumentParser(description="Reconstruct 3D FM-AFM potential energy surfaces.")
    ap_cli.add_argument("--mode", choices=("synthetic", "real-copc"), default="synthetic")
    ap_cli.add_argument("--seed", type=int, default=0, help="Synthetic surface seed (default: 0)")
    ap_cli.add_argument("--noise-scale", type=float, default=1.0, help="Noise multiplier on synthetic simulator (default: 1.0)")
    ap_cli.add_argument("--noise-csv", type=Path, default=None, help="Optional empirical noise profile CSV")
    ap_cli.add_argument("--hdf5", type=Path, default=Path("artifacts/data/CoPc_Current_FrequencyShift_clean.h5"))
    ap_cli.add_argument("--tipvoxel", type=Path, default=Path("third_party/TipVoxel"))
    ap_cli.add_argument("--out", type=Path, default=Path("runs/replay"))
    args = ap_cli.parse_args()

    if args.mode == "synthetic":
        run_synthetic_demo(
            seed=args.seed,
            noise_scale=args.noise_scale,
            noise_csv=args.noise_csv,
            out_dir=args.out,
        )
    else:
        run_real_copc_demo(hdf5_path=args.hdf5, tipvoxel_dir=args.tipvoxel, out_dir=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
