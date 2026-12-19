"""METRIX-U1 v1.0.1 verification addendum (separately versioned; does NOT overwrite v1.0.0 results).

Checks requested in the final completion directive (2026-12-18):
  5.4  Does the symmetric range f +/- u_sens actually contain the threshold-perturbed fused estimates?
       (asymmetry, independent per-view perturbation, SE calibration offset, clipping)
  5.2  Exchangeability of the cross-fit residuals used for B_train vs the outer two-specimen fit.
  5.3  BSE-high usefulness: correlation vs retrospective error change vs training-predicted policy decision.
  5.1  Common-mode energy fraction: decomposition only.

Writes claude_u1/results_v101/{u1_v101_sensitivity.csv, u1_v101_verification.json}.
Usage: python claude_u1/verify_u1_v101.py --data G:/michack3-work/data/processed
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from reliable_sem.core import Dataset, otsu  # noqa: E402
from reliable_sem.v1 import NormalizedStore  # noqa: E402
from reliable_sem.v1_final import FinalConfig, fit_final_v1  # noqa: E402
from metrix_u1 import DELTA, GuardedStore, guarded_labels, stage_measure, _view_measure  # noqa: E402

VERSION = "1.0.1-verification"


def frac_at(a, t, bright):
    m = a > t
    return float((m if bright else ~m).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="G:/michack3-work/data/processed")
    ap.add_argument("--out", default=str(HERE / "results_v101"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = Dataset(args.data)
    store = NormalizedStore(ds)
    rows = []
    outer_res = {}
    for held, train, test in ds.folds():
        test_rois = [r["roi"] for r in test]
        v1 = fit_final_v1(train, GuardedStore(store, test_rois), guarded_labels(ds.label, test_rois), FinalConfig())
        base, off = v1.base, float(v1.se_offset)
        for r in test:
            roi = r["roi"]
            meas = {v: _view_measure(store(roi, v), v, base) for v in ("bse_low", "se_low", "bse_high")}
            st = stage_measure(meas, "bse_low", off)
            f = st["fused"]
            # perturbed fused values: BSE and SE thresholds each in {t-d, t, t+d}
            pert = {}
            for db, ds_ in itertools.product((-DELTA, 0.0, DELTA), repeat=2):
                ab = store(roi, "bse_low"); as_ = store(roi, "se_low")
                yb = frac_at(ab, otsu(ab) + db, base.parameters["bse_low"][1])
                ys_raw = frac_at(as_, otsu(as_) + ds_, base.parameters["se_low"][1])
                ys = float(np.clip(ys_raw + off, 0, 1))
                pert[(db, ds_)] = (0.5 * (yb + ys), ys_raw + off)
            fvals = [v[0] for k, v in pert.items() if k != (0.0, 0.0)]
            comono = [pert[(-DELTA, -DELTA)][0], pert[(DELTA, DELTA)][0]]
            u = st["u_sens"]
            lo_s, hi_s = f - u, f + u
            eps = 1e-12
            se_clipped = any((v[1] < 0 or v[1] > 1) for v in pert.values())
            rows.append({
                "roi": roi, "specimen": held, "fused": f, "u_sens_pp": 100 * u,
                "f_both_minus": comono[0], "f_both_plus": comono[1],
                "f_min_9grid": min(fvals), "f_max_9grid": max(fvals),
                "asym_down_pp": 100 * (f - min(fvals)), "asym_up_pp": 100 * (max(fvals) - f),
                "sym_contains_both_comonotone": bool(lo_s - eps <= min(comono) and max(comono) <= hi_s + eps),
                "sym_contains_all_9grid": bool(lo_s - eps <= min(fvals) and max(fvals) <= hi_s + eps),
                "se_cal_clipped_any": se_clipped,
                "v101_sens_lo": min(fvals + [f]), "v101_sens_hi": max(fvals + [f]),
            })
            truth = float(ds.label(roi).mean())  # evaluation only, after all measurements of this ROI
            outer_res[roi] = {"specimen": held, "res_stage1": truth - f,
                              "res_stage2": truth - stage_measure(meas, "bse_high", off)["fused"]}

    with open(out / "u1_v101_sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 5.2 exchangeability: cross-fit (1-specimen models) vs outer (2-specimen models) residual scale
    tr = list(csv.DictReader(open(HERE / "results" / "u1_training_crossfit_records.csv")))
    cf_spec = {}
    for x in tr:
        cf_spec.setdefault((x["outer_held_out"], x["specimen"]), []).append(float(x["res_stage1"]))
    cf_means = [abs(np.mean(v)) * 100 for v in cf_spec.values()]
    out_spec = {}
    for roi, d in outer_res.items():
        out_spec.setdefault(d["specimen"], []).append(d["res_stage1"])
    outer_means = {s: 100 * float(np.mean(v)) for s, v in out_spec.items()}
    # same specimen, two different model fits: crossfit residual (1-spec model) vs outer residual (2-spec model)
    same_spec = {}
    for (fold, sp), v in cf_spec.items():
        same_spec.setdefault(sp, []).append(round(100 * float(np.mean(v)), 3))

    # ---- 5.3 VOI
    voi = list(csv.DictReader(open(HERE / "results" / "u1_voi_retrospective.csv")))

    rb = np.array([float(x["res_bse_low"]) for x in tr]); rs = np.array([float(x["res_se_cal"]) for x in tr])
    rh = np.array([float(x["res_bse_high"]) for x in tr])
    c2 = (rb + rs) / 2; d2 = (rb - rs) / 2
    R3 = np.stack([rb, rs, rh], 1); c3 = R3.mean(1, keepdims=True)
    frac3 = float((3 * (c3[:, 0] ** 2)).sum() / (R3 ** 2).sum())
    frac2 = float((2 * c2 ** 2).sum() / (2 * c2 ** 2 + 2 * d2 ** 2).sum())
    imp = np.array([float(v["observed_improvement_pp"]) for v in voi])
    flips = sum(v["within_5pp_after"] != v["within_5pp_before"] for v in voi)
    summary = {
        "version": VERSION, "delta": DELTA,
        "5.4_sensitivity": {
            "n_rois": len(rows),
            "n_sym_contains_both_comonotone": sum(r["sym_contains_both_comonotone"] for r in rows),
            "n_sym_contains_all_9grid": sum(r["sym_contains_all_9grid"] for r in rows),
            "n_se_cal_clipped_any": sum(r["se_cal_clipped_any"] for r in rows),
            "max_asymmetry_pp": max(abs(r["asym_up_pp"] - r["asym_down_pp"]) for r in rows),
            "interpretation": ("u_sens = mean of per-view half-ranges is an average sensitivity magnitude; the symmetric "
                               "range f +/- u_sens is NOT guaranteed to contain the threshold-perturbed fused "
                               "estimates. v1.0.1 reports the asymmetric [min,max] over the 3x3 perturbation grid as "
                               "a separate column; v1.0.0 numbers are retained unchanged."),
        },
        "5.2_exchangeability": {
            "crossfit_specimen_mean_abs_residual_pp(1-spec models)": [round(x, 3) for x in cf_means],
            "outer_specimen_mean_residual_pp(2-spec models)": outer_means,
            "crossfit_specimen_mean_residual_pp_by_specimen": same_spec,
            "conclusion": ("B_train is computed from residuals of single-specimen models, whereas the outer estimate "
                           "uses a two-specimen model; the residuals come from different estimators, so b_new, b_1, b_2 "
                           "are not exchangeable by construction, and with only 3 specimens exchangeability cannot be "
                           "tested. The previously stated 2/3 rank bound is withdrawn (and under exchangeability it "
                           "would be an equality 2/3, not an upper bound)."),
        },
        "5.1_common_mode": {
            "n_crossfit_records": int(len(tr)),
            "frac_energy_common_3view(bse_low,se_cal,bse_high)": frac3,
            "frac_energy_common_2view(bse_low,se_cal)=estimator_pair": frac2,
            "corr_res_bse_low_bse_high": float(np.corrcoef(rb, rh)[0, 1]),
            "corr_res_bse_low_se_cal": float(np.corrcoef(rb, rs)[0, 1]),
            "interpretation": ("Energy fractions are an algebraic decomposition of training cross-fit residuals "
                               "(reference minus estimate) into the mean across views and deviations from it. The "
                               "3-view figure counts two nearly identical BSE measurements, which inflates the "
                               "common share; the 2-view (estimator) figure is reported alongside. Neither number "
                               "attributes error to a physical cause: the common part mixes reference-annotation "
                               "error, specimen-level segmentation/threshold bias, SE-offset transfer error and "
                               "etching/contrast effects, which are not separable with 3 specimens."),
        },
        "5.3_voi": {
            "n": len(voi),
            "retro_mean_improvement_pp": float(imp.mean()), "retro_median_improvement_pp": float(np.median(imp)),
            "retro_n_improved": int((imp > 0).sum()), "retro_max_improvement_pp": float(imp.max()),
            "retro_min_improvement_pp": float(imp.min()),
            "retro_5pp_status_changes": int(flips),
            "note": ("Correlation 0.97 (training) is not evidence of zero information: the retrospective error "
                     "changes above are the direct measure, were computed with views the U1 policy did NOT acquire, "
                     "and say nothing about prospective acquisition on new specimens or other segmenters."),
        },
        "outer_residuals_pp": {k: {"specimen": v["specimen"], "res_stage1_pp": 100 * v["res_stage1"],
                                   "res_stage2_pp": 100 * v["res_stage2"]} for k, v in outer_res.items()},
    }
    (out / "u1_v101_verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "outer_residuals_pp"}, indent=2))
    for r in rows:
        print(f"{r['roi']:32s} f={100*r['fused']:6.2f} u_sens={r['u_sens_pp']:5.2f} down={r['asym_down_pp']:5.2f} "
              f"up={r['asym_up_pp']:5.2f} comono_ok={r['sym_contains_both_comonotone']} grid_ok={r['sym_contains_all_9grid']} "
              f"clip={r['se_cal_clipped_any']}")


if __name__ == "__main__":
    main()
