"""Offline reproducible replay for MIC3 Task 1.15 (Detect first contact on force curves).

Python 3.10+ standard library only. No arguments required. CWD-independent.
Verifies SHA-256 digests of the compact evidence tables and packaged standalone
solver files (excluding external model weights), recomputes real-map repeatability,
simulation MAE, realism-classifier, and development-gate metrics directly from
saved rows, and rejects tampering even under `python3 -O`.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent

EXPECTED_SHA256 = {
    "evidence_real_maps.csv": "4d3052dae0360f91b636f4feda571a4cfe7a6c5f1ccd5dabbc9fb4ef9b948086",
    "evidence_simulation.csv": "d7cceb4170ce4b7464b06b7a22aa5f1381bf4841cb5909ba86662f46afc110dd",
    "evidence_realism.csv": "63121f9f0d18b58dab30196988c6cb7067810a3a4ec4b965047d1529a591e03c",
    "evidence_development.csv": "7a51c7d6b86954cc7e4349020b14c37f1f73540544c01f73eeafb1fc4eacf76b",
    "solver/detector.py": "8e0a83d6a5459f46c86142e3d0b0215ccca452b0b1eaca100ae53273862935fd",
    "solver/detector_config.json": "108eda242f38d23df84574a13c52e12ed7f186103f0f884f766d1e4d14aa2820",
    "solver/analysis.py": "de5adb178f00ca013f18baead6ff1c99553cb015ca4a690d0013f8947334ad11",
    "solver/config.json": "368578eed08575c405ee57303f1d005cfe5dfca832b7c00f3b93febc3e4abc14",
    "solver/summarize.py": "fc1bcaa351546febeda826e29e45ac6a8f7c59ac6cc1f0d7595a3c9a85190c94",
    "solver/contact.py": "51b1eae65653b244cac24317c312bf9044e6415e4a371e1ea6e6e900ded17dd9",
    "solver/requirements.txt": "62668f6c0feb75f040fcd9c687628f4dd0163d24eb00e1a00423f29871603033",
}

EXPECTED_REAL_MEDIANS_NM = {
    "raw": 1.43,
    "constant": 1.43,
    "physics_v3": 3.84,
    "two_line": 3.22,
    "learned_old": 3.25,
    "variance_ratio": 3.58,
    "threshold_3sigma": 15.14,
    "physical_prior": 3.16,
    "peak_phase": 1.93,
    "shrink_25": 1.58,
    "shrink_50": 2.22,
    "shrink_75": 2.99,
}

EXPECTED_SIM_MAE = {
    "physics_posterior": 2.66,
    "two_line": 6.42,
    "old_learned": 12.72,
    "variance_ratio": 14.52,
    "3sigma": 22.50,
}

LIMITATIONS = [
    "Real WaveMode curves lack ground-truth contact labels; the real endpoint measures forward/backward height repeatability on steep pixels only.",
    "Simulation and real endpoints are distinct and must not be conflated: physics v3 wins on synthetic curves (MAE 2.66 vs two-line 6.42 samples) but worsens real steep mismatch on 6/6 held-out maps (median 3.84 vs raw 1.43 nm).",
    "Realism classifier separated real vs simulated curves at 100.0% balanced accuracy in round 3 (limit 70.0%), so synthetic results do not validate real-curve performance.",
    "Five of six held-out maps are repeated scans of one PS-LDPE film and are not independent films; P23a shift (0, 5) hits the +-5 px registration search boundary.",
    "Development gates failed (best shrink_25 gain 0.94% vs 10% gate; slope and feedback gates 1/3 each vs 2/3 required); external comparator weight file model.npz is excluded from this public package.",
    "Earlier v3 example extraction hashed withheld file bytes without decoding or scoring those curves.",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_verified_bytes(rel: str, normalize_lf: bool = False) -> bytes:
    path = HERE / rel
    require(path.is_file(), f"missing required file: {rel}")
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    require(digest == EXPECTED_SHA256[rel], f"sha256 mismatch for {rel}: got {digest}")
    return data


def load_csv(rel: str) -> list[dict[str, str]]:
    raw = read_verified_bytes(rel, normalize_lf=True)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def main() -> int:
    # Verify all packaged solver files
    for rel in EXPECTED_SHA256:
        if rel.startswith("solver/"):
            read_verified_bytes(rel, normalize_lf=False)

    # 1. Held-out real maps (6 rows)
    real_rows = load_csv("evidence_real_maps.csv")
    require(len(real_rows) == 6, f"expected 6 held-out real maps, got {len(real_rows)}")
    require(
        [r["scan"] for r in real_rows] == ["S20", "P23a", "P23c", "P22b", "P23b", "P22d"],
        "unexpected held-out scan order",
    )

    raw_steep = [float(r["raw_steep_nm"]) for r in real_rows]
    v3_steep = [float(r["physics_v3_steep_nm"]) for r in real_rows]
    gains_pct = [100.0 * (a - b) / a for a, b in zip(raw_steep, v3_steep)]

    real_medians_full = {
        "raw": median(raw_steep),
        "constant": median(float(r["constant_steep_nm"]) for r in real_rows),
        "physics_v3": median(v3_steep),
        "two_line": median(float(r["two_line_steep_nm"]) for r in real_rows),
        "learned_old": median(float(r["learned_old_steep_nm"]) for r in real_rows),
        "variance_ratio": median(float(r["variance_ratio_steep_nm"]) for r in real_rows),
        "threshold_3sigma": median(float(r["threshold_3sigma_steep_nm"]) for r in real_rows),
        "physical_prior": median(float(r["physical_prior_steep_nm"]) for r in real_rows),
        "peak_phase": median(float(r["peak_phase_steep_nm"]) for r in real_rows),
        "shrink_25": median(float(r["shrink_25_steep_nm"]) for r in real_rows),
        "shrink_50": median(float(r["shrink_50_steep_nm"]) for r in real_rows),
        "shrink_75": median(float(r["shrink_75_steep_nm"]) for r in real_rows),
    }
    real_medians_2dp = {k: round(v, 2) for k, v in real_medians_full.items()}
    require(
        real_medians_2dp == EXPECTED_REAL_MEDIANS_NM,
        f"real median mismatch: {real_medians_2dp}",
    )
    require(
        abs(real_medians_full["raw"] - real_medians_full["constant"]) < 1e-12,
        "constant phase must match raw height mismatch",
    )

    improved_raw = sum(b < a for a, b in zip(raw_steep, v3_steep))
    mean_gain_pct = mean(gains_pct)
    all_worsened_gt5 = sum(
        float(r["physics_v3_all_nm"]) > 1.05 * float(r["raw_all_nm"]) for r in real_rows
    )
    wrong_sign_worse = sum(
        float(r["wrong_sign_steep_nm"]) > float(r["physics_v3_steep_nm"]) for r in real_rows
    )
    shuffle_lost_half = sum(
        float(r["shuffle_steep_nm"])
        >= float(r["physics_v3_steep_nm"])
        + max((float(r["raw_steep_nm"]) - float(r["physics_v3_steep_nm"])) / 2.0, 0.0)
        for r in real_rows
    )
    feedback_abs_fell = sum(
        abs(float(r["physics_v3_feedback_rho"])) < abs(float(r["raw_feedback_rho"]))
        for r in real_rows
    )
    step_kept_80 = sum(float(r["step_retention"]) >= 0.8 for r in real_rows)
    roughness_kept_80 = sum(float(r["roughness_retention"]) >= 0.8 for r in real_rows)
    unc_improves = sum(float(r["unc_kept_05"]) < float(r["unc_kept_1"]) for r in real_rows)

    real_counts = {
        "maps": len(real_rows),
        "improved_raw": improved_raw,
        "all_score_worsened_gt5pct": all_worsened_gt5,
        "wrong_sign_worse": wrong_sign_worse,
        "shuffle_lost_half_gain": shuffle_lost_half,
        "feedback_abs_fell": feedback_abs_fell,
        "step_kept_80pct": step_kept_80,
        "roughness_kept_80pct": roughness_kept_80,
        "uncertainty_rejection_improves": unc_improves,
    }
    require(
        real_counts
        == {
            "maps": 6,
            "improved_raw": 0,
            "all_score_worsened_gt5pct": 6,
            "wrong_sign_worse": 6,
            "shuffle_lost_half_gain": 6,
            "feedback_abs_fell": 4,
            "step_kept_80pct": 3,
            "roughness_kept_80pct": 5,
            "uncertainty_rejection_improves": 3,
        },
        f"real counts mismatch: {real_counts}",
    )
    require(round(mean_gain_pct, 3) == -161.986, f"mean_gain_pct mismatch: {mean_gain_pct}")

    by_scan = {r["scan"]: r for r in real_rows}
    require(
        int(by_scan["P23a"]["shift_y"]) == 0 and int(by_scan["P23a"]["shift_x"]) == 5,
        "P23a search boundary shift check mismatch",
    )

    # 2. Simulation benchmark (15 rows = 5 methods x 3 families x 500 curves = 1500 curves/method)
    sim_rows = load_csv("evidence_simulation.csv")
    require(len(sim_rows) == 15, f"expected 15 simulation rows, got {len(sim_rows)}")
    sim_by_method: dict[str, list[dict[str, str]]] = {}
    for row in sim_rows:
        sim_by_method.setdefault(row["method"], []).append(row)
    require(
        set(sim_by_method.keys()) == set(EXPECTED_SIM_MAE.keys()),
        f"unexpected simulation methods: {sorted(sim_by_method)}",
    )
    sim_overall_mae = {}
    sim_total_curves = None
    for method, block in sim_by_method.items():
        require(len(block) == 3, f"expected 3 families for {method}")
        ns = [int(r["n"]) for r in block]
        require(ns == [500, 500, 500], f"unexpected family sample sizes for {method}: {ns}")
        sim_total_curves = sum(ns)
        weighted_mae = sum(int(r["n"]) * float(r["mean_abs_error"]) for r in block) / sim_total_curves
        sim_overall_mae[method] = weighted_mae
        require(
            all(int(r["failed_predictions"]) == 0 for r in block),
            f"unexpected failed predictions for {method}",
        )
    sim_mae_2dp = {k: round(v, 2) for k, v in sim_overall_mae.items()}
    require(sim_mae_2dp == EXPECTED_SIM_MAE, f"simulation MAE mismatch: {sim_mae_2dp}")

    v3_sim_block = sim_by_method["physics_posterior"]
    v3_cov = sum(int(r["n"]) * float(r["interval_coverage"]) for r in v3_sim_block) / sim_total_curves
    v3_wid = (
        sum(int(r["n"]) * float(r["interval_width_samples"]) for r in v3_sim_block) / sim_total_curves
    )
    require(round(v3_cov, 3) == 0.894, f"v3 simulation coverage mismatch: {v3_cov}")
    require(round(v3_wid, 2) == 18.14, f"v3 simulation width mismatch: {v3_wid}")

    # 3. Realism classifier (3 rounds, 2400 held-out curves each)
    realism_rows = load_csv("evidence_realism.csv")
    require(len(realism_rows) == 3, f"expected 3 realism rounds, got {len(realism_rows)}")
    realism_bal_acc = []
    for row in realism_rows:
        tp = int(row["tp_real"])
        fn = int(row["fn_real"])
        fp = int(row["fp_sim"])
        tn = int(row["tn_sim"])
        require(tp + fn == 1200 and fp + tn == 1200, "unexpected realism holdout class counts")
        bal = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
        limit = float(row["pass_limit"])
        require(limit == 0.70, f"unexpected realism limit: {limit}")
        realism_bal_acc.append(round(bal, 6))
    require(
        realism_bal_acc == [1.0, 0.999583, 1.0],
        f"realism balanced accuracy mismatch: {realism_bal_acc}",
    )
    realism_passes = any(acc <= 0.70 for acc in realism_bal_acc)
    require(not realism_passes, "realism gate should fail")

    # 4. Development gate check (11 methods across 3 dev maps)
    dev_rows = load_csv("evidence_development.csv")
    require(len(dev_rows) == 11, f"expected 11 development rows, got {len(dev_rows)}")
    dev_by_method = {r["method"]: r for r in dev_rows}
    raw_dev = float(dev_by_method["constant"]["raw_dev_median_steep_nm"])
    dev_gains = {
        m: 100.0 * (raw_dev - float(r["dev_median_steep_nm"])) / raw_dev
        for m, r in dev_by_method.items()
    }
    best_dev_method = max(dev_gains, key=lambda m: dev_gains[m])
    best_dev_gain_pct = dev_gains[best_dev_method]
    require(best_dev_method == "shrink_25", f"unexpected best dev method: {best_dev_method}")
    require(round(best_dev_gain_pct, 2) == 0.94, f"best dev gain mismatch: {best_dev_gain_pct}")
    slope_gate = int(dev_rows[0]["slope_gate_maps"])
    fb_gate = int(dev_rows[0]["feedback_gate_maps"])
    req_gate = int(dev_rows[0]["required_maps"])
    require(
        slope_gate == 1 and fb_gate == 1 and req_gate == 2,
        "development power gate mismatch",
    )

    report = {
        "task": "1.15",
        "scope": "offline replay of 6 held-out real maps, 1500 simulated curves (3x500), 3 realism-classifier rounds, 11 development-gate rows, and 7 standalone solver files (no model.npz)",
        "verified_files": len(EXPECTED_SHA256),
        "real_heldout": {
            "maps": 6,
            "median_steep_nm": {k: round(v, 4) for k, v in real_medians_full.items()},
            "improved_vs_raw": f"{improved_raw}/6",
            "mean_map_gain_pct": round(mean_gain_pct, 3),
            "counts": real_counts,
        },
        "simulation": {
            "curves_per_method": sim_total_curves,
            "mae_samples": {k: round(v, 4) for k, v in sim_overall_mae.items()},
            "physics_posterior_interval_coverage": round(v3_cov, 4),
            "physics_posterior_interval_width_samples": round(v3_wid, 4),
        },
        "realism_classifier": {
            "rounds_balanced_accuracy": realism_bal_acc,
            "pass_limit": 0.70,
            "passes": realism_passes,
        },
        "development_gates": {
            "dev_maps": 3,
            "best_method": best_dev_method,
            "best_gain_pct": round(best_dev_gain_pct, 4),
            "required_gain_pct": 10.0,
            "slope_gate": f"{slope_gate}/3 (required {req_gate}/3)",
            "feedback_gate": f"{fb_gate}/3 (required {req_gate}/3)",
        },
        "limitations": LIMITATIONS,
    }
    print(
        "PASS 1.15 | scope=offline_saved_rows+solver_digests "
        f"| files={len(EXPECTED_SHA256)} "
        f"| real_steep_median_nm raw={real_medians_2dp['raw']:.2f} v3={real_medians_2dp['physics_v3']:.2f} "
        f"two_line={real_medians_2dp['two_line']:.2f} learned={real_medians_2dp['learned_old']:.2f} "
        f"improved={improved_raw}/6 mean_gain={mean_gain_pct:.3f}% "
        f"| sim_mae_samples v3={sim_mae_2dp['physics_posterior']:.2f} two_line={sim_mae_2dp['two_line']:.2f} (n={sim_total_curves}) "
        f"| realism_r3_bal_acc={realism_bal_acc[-1]:.3f} (FAILS<=0.70)"
    )
    print(json.dumps(report, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL 1.15 {exc}", file=sys.stderr)
        sys.exit(1)
