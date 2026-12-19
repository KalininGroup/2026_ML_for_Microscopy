"""Cycle 10 Runner: Official pycroscopy/DTMicroscope Stress Test (Option A) & Active Bias-Sweep Agent (Option B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.active_sweep import run_autonomous_active_sweep
from spectrotrack.dt_twin import run_dt_stress_test
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.visualize import plot_autonomous_active_sweep, plot_dt_stress_test


def main():
    out_dir = ROOT / "outputs" / "digital_twin"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real Dataset 1 (86 nm, 2 defects) & Dataset 3 (10 nm, 1 defect)
    ds1_frames, ds1_dir = load_ibw_dataset(ROOT / "data" / "raw" / "Dataset 1", sweep_direction="pos_to_neg")
    ds3_frames, ds3_dir = load_ibw_dataset(ROOT / "data" / "raw" / "Dataset 3", sweep_direction="pos_to_neg")

    print("=== OPTION A: Official DTMicroscope AFM Artefact Stress Test (Real Dataset 1) ===", flush=True)
    stress_ds1 = run_dt_stress_test(ds1_frames, "Dataset 1", sweep_direction=ds1_dir)
    stress_ds1.to_csv(out_dir / "dt_stress_test_dataset1.csv", index=False)
    plot_dt_stress_test(stress_ds1, out_dir / "fig5_dt_stress_test_dataset1.png")
    print(stress_ds1.to_string(index=False), flush=True)

    print("\n=== OPTION B: Autonomous GP-Uncertainty Active Bias-Sweep Agent (Real Dataset 1 & Dataset 3) ===", flush=True)
    act_ds1 = run_autonomous_active_sweep(ds1_frames, "Dataset 1", sweep_direction=ds1_dir, max_budget=16, target_report_budget=12)
    act_ds1.budget_curve.to_csv(out_dir / "active_sweep_dataset1.csv", index=False)
    plot_autonomous_active_sweep(act_ds1, out_dir / "fig6_active_sweep_dataset1.png")
    print("\n--- Dataset 1 Active Sweep Budget Curve ---", flush=True)
    print(act_ds1.budget_curve.to_string(index=False), flush=True)
    print("Dataset 1 chosen bias sequence (first 12):", [round(b, 2) for b in act_ds1.chosen_biases_v[:12]], flush=True)

    act_ds3 = run_autonomous_active_sweep(ds3_frames, "Dataset 3", sweep_direction=ds3_dir, max_budget=16, target_report_budget=12)
    act_ds3.budget_curve.to_csv(out_dir / "active_sweep_dataset3.csv", index=False)
    plot_autonomous_active_sweep(act_ds3, out_dir / "fig6_active_sweep_dataset3.png")
    print("\n--- Dataset 3 Active Sweep Budget Curve ---", flush=True)
    print(act_ds3.budget_curve.to_string(index=False), flush=True)
    print("Dataset 3 chosen bias sequence (first 12):", [round(b, 2) for b in act_ds3.chosen_biases_v[:12]], flush=True)

    summary = {
        "digital_twin_backend": "pycroscopy/DTMicroscope (AFM_Microscope)",
        "option_a_dataset1_regimes": stress_ds1.to_dict(orient="records"),
        "option_b_dataset1_chosen_12": [round(b, 2) for b in act_ds1.chosen_biases_v[:12]],
        "option_b_dataset1_k12": act_ds1.budget_curve.loc[act_ds1.budget_curve["budget_k"] == 12].iloc[0].to_dict(),
        "option_b_dataset3_chosen_12": [round(b, 2) for b in act_ds3.chosen_biases_v[:12]],
        "option_b_dataset3_k12": act_ds3.budget_curve.loc[act_ds3.budget_curve["budget_k"] == 12].iloc[0].to_dict(),
    }
    (out_dir / "digital_twin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DigitalTwin] Saved all Option A + Option B artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
