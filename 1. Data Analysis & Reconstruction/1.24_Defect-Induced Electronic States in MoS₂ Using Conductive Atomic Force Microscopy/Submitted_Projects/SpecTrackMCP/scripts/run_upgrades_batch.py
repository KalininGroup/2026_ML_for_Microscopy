"""Execute Upgrades #2 (asinh Active Sweep) and #3 (Sweep-Invariant Clustering) on real Datasets 1–4."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.active_sweep import run_autonomous_active_sweep
from spectrotrack.classify import classify_defects_multimodal
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.visualize import plot_autonomous_active_sweep, plot_multimodal_classification


def main():
    # 1. Sweep-invariant re-clustering on real Datasets 1–4
    real_root = ROOT / "outputs" / "real_run"
    df = pd.read_csv(real_root / "multimodal_defect_catalog.csv")
    smap = {}
    for _, r in df.iterrows():
        gp = pd.read_csv(real_root / r["dataset"] / f"{r['defect_id']}_gp_spectroscopy.csv")
        smap[r["uid"]] = SimpleNamespace(
            bias_grid_v=gp["bias_v"].values,
            gp_didv_excess_s=(gp["gp_didv_def_nS"].values - gp["gp_didv_bg_nS"].values) * 1e-9,
        )
    cdf, sim = classify_defects_multimodal(df.to_dict(orient="records"), smap, distance_threshold=0.95)
    cdf.to_csv(real_root / "multimodal_defect_catalog.csv", index=False)
    plot_multimodal_classification(cdf, sim, real_root / "fig4_multimodal_classification.png")
    print("=== Sweep-Invariant Clustering (DS1–DS4) ===", flush=True)
    print(cdf[["uid", "cluster_id", "r_elec_median_nm", "primary_midgap_rel_pos", "hysteresis_index"]].to_string(index=False), flush=True)

    # 2. Upgraded Option B Active Sweep (asinh in-gap GP + spacing) on real Dataset 1 & Dataset 3
    dt_out = ROOT / "outputs" / "digital_twin"
    dt_out.mkdir(parents=True, exist_ok=True)
    for ds_name in ("Dataset 1", "Dataset 3"):
        frames, sdir = load_ibw_dataset(ROOT / "data" / "raw" / ds_name, sweep_direction="pos_to_neg")
        res = run_autonomous_active_sweep(frames, ds_name, sweep_direction=sdir, max_budget=16, target_report_budget=12)
        tag = ds_name.lower().replace(" ", "")
        res.budget_curve.to_csv(dt_out / f"active_sweep_{tag}.csv", index=False)
        plot_autonomous_active_sweep(res, dt_out / f"fig6_active_sweep_{tag}.png")
        print(f"\n=== Upgraded Option B ({ds_name}) ===", flush=True)
        print(f"ROI row fraction={res.roi_row_fraction} | Bias-only saved={res.scan_time_saved_pct}% | JOINT Spatial+Bias saved={res.joint_spatial_bias_saved_pct}% | Early-stop K={res.early_stop_k}", flush=True)
        print(res.budget_curve[["budget_k", "scan_time_saved_pct", "joint_spatial_bias_saved_pct", "active_iv_rmse_nA", "uniform_iv_rmse_nA", "active_iv_corr", "active_excess_didv_corr", "uniform_excess_didv_corr", "active_midgap_recall"]].to_string(index=False), flush=True)
        print("Chosen 12 biases:", [round(b, 2) for b in res.chosen_biases_v[:12]], flush=True)


if __name__ == "__main__":
    main()
