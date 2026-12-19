"""Retrospective/exploratory outer evaluation of METRIX-v2 variants (see PREREGISTRATION.md).

Usage: python metrix_v2/run_v2.py [--data G:/michack3-work/data/processed]
Held-out labels are read only after all decisions of a fold have been stored.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from reliable_sem.core import Dataset, iou  # noqa: E402
from reliable_sem.v1 import NormalizedStore  # noqa: E402
from metrix_v2 import (TOL_PP, VARIANTS, GuardedStore, PairOnlyStore, decide, fit_v2,  # noqa: E402
                       fuse, guarded_labels, pair_evidence)

SEEDS = tuple(range(20))


def summarize(rows):
    specs = sorted({r["specimen"] for r in rows})
    per = []
    for s in specs:
        rs = [r for r in rows if r["specimen"] == s]
        acc = [r for r in rs if r["accepted"]]
        per.append({
            "specimen": s, "n": len(rs), "n_accepted": len(acc),
            "coverage": len(acc) / len(rs),
            "all_mae_pp": float(np.mean([r["error_pp"] for r in rs])),
            "acc_mae_pp": float(np.mean([r["error_pp"] for r in acc])) if acc else None,
            "acc_iou": float(np.mean([r["iou"] for r in acc])) if acc else None,
            "wrong_stops": int(sum(r["error_pp"] > TOL_PP for r in acc)),
            "cost": float(sum(r["cost_proxy"] for r in rs)),
        })

    def macro(k):
        v = [p[k] for p in per if p[k] is not None]
        return float(np.mean(v)) if v else None

    acc_all = [r for r in rows if r["accepted"]]
    return {
        "n_rois": len(rows), "n_accepted": len(acc_all),
        "coverage": len(acc_all) / len(rows),
        "all_region_macro_mae_pp": macro("all_mae_pp"),
        "accepted_macro_mae_pp": macro("acc_mae_pp"),
        "accepted_macro_iou": macro("acc_iou"),
        "wrong_stops_5pp": int(sum(p["wrong_stops"] for p in per)),
        "n_acquisitions": int(sum(r["n_acquisitions"] for r in rows)),
        "total_cost_proxy": float(sum(r["cost_proxy"] for r in rows)),
        "per_specimen": per,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="G:/michack3-work/data/processed")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = Dataset(args.data)
    store = NormalizedStore(ds)
    rows, folds_meta = [], []
    random_rows = []

    for fold_index, (held, train, test) in enumerate(ds.folds()):
        forbidden = {r["roi"] for r in test}
        gstore = GuardedStore(store, forbidden)
        glabels = guarded_labels(ds.label, forbidden)
        model = fit_v2(train, gstore, glabels)
        assert held not in model.training_specimens

        # ---- decisions: image-only, bse_low + se_low only, no labels ----
        pstore = PairOnlyStore(store)
        stored = []
        for region in test:
            ev = pair_evidence(model.v1, region, pstore)
            decs = {v: decide(model, ev, v) for v in VARIANTS + ("V2_pair_w",)}
            stored.append((region, ev, decs))
        assert all(v in ("bse_low", "se_low") for _, v in pstore.reads)

        # ---- evaluator-only label access starts here ----
        for region, ev, decs in stored:
            truth = ds.label(region["roi"])
            ref = float(truth.mean())
            for v, d in decs.items():
                err = 100.0 * abs(d["prediction_fraction"] - ref)
                rows.append({
                    "policy": v, "outer_fold_held_out": held, "specimen": region["specimen"],
                    "roi": region["roi"], "w": model.w, "gate": d["gate"],
                    "prediction_fraction": d["prediction_fraction"], "reference_fraction": ref,
                    "error_pp": err, "iou": iou(ev["low_mask"], truth),
                    "accepted": d["accepted"], "wrong_stop": bool(d["accepted"] and err > TOL_PP),
                    "requested": d["requested"], "n_acquisitions": d["n_acquisitions"],
                    "cost_proxy": d["cost_proxy"], "low_pred": ev["low_pred"],
                    "se_pred": ev["se_pred"], "D": ev["D"], "frac_disagree": ev["frac_disagree"],
                })

        # ---- matched-coverage random gate (same #accepted per fold, 20 seeds) ----
        for v in VARIANTS:
            n_acc = sum(1 for _, _, d in stored if d[v]["accepted"])
            for seed in SEEDS:
                rng = np.random.default_rng([seed, fold_index, VARIANTS.index(v)])
                chosen = set(int(i) for i in rng.choice(len(stored), size=n_acc, replace=False)) if n_acc else set()
                for i, (region, ev, decs) in enumerate(stored):
                    ref = float(ds.label(region["roi"]).mean())
                    err = 100.0 * abs(decs[v]["prediction_fraction"] - ref)
                    random_rows.append({
                        "policy": f"random_gate_matched_{v}", "seed": seed,
                        "specimen": region["specimen"], "roi": region["roi"], "error_pp": err,
                        "iou": iou(ev["low_mask"], ds.label(region["roi"])),
                        "accepted": i in chosen, "n_acquisitions": 2, "cost_proxy": ev["cost_proxy"],
                    })

        folds_meta.append({
            "outer_fold_held_out": held, "training_specimens": list(model.training_specimens),
            "w": model.w, "T_b": model.T_b, "k_c": model.k_c,
            "se_offset": model.v1.se_offset,
            "inner_records": [{k: r[k] for k in ("roi", "specimen", "inner_held", "low_pred",
                                                  "se_pred", "D", "frac_disagree", "truth")}
                              for r in model.inner_records],
        })

    # ---- sanity: w=0.5 reproduces frozen METRIX_pair ----
    frozen = {}
    with (ROOT / "results/v1_outer/rows.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] == "METRIX_pair":
                frozen[r["roi"]] = float(r["prediction_fraction"])
    v2_half = {}
    for r in rows:
        if r["policy"] == "V2a":
            v2_half[r["roi"]] = 0.5 * r["low_pred"] + 0.5 * r["se_pred"]
    pair_max_abs_diff = max(abs(v2_half[k] - frozen[k]) for k in frozen)

    # ---- summaries ----
    summary = {v: summarize([r for r in rows if r["policy"] == v]) for v in VARIANTS + ("V2_pair_w",)}
    rand = {}
    for v in VARIANTS:
        per_seed = [summarize([r for r in random_rows if r["policy"] == f"random_gate_matched_{v}" and r["seed"] == s])
                    for s in SEEDS]
        rand[v] = {k: {"mean": float(np.mean([p[k] for p in per_seed if p[k] is not None])) if any(p[k] is not None for p in per_seed) else None,
                       "sd": float(np.std([p[k] for p in per_seed if p[k] is not None], ddof=1)) if sum(p[k] is not None for p in per_seed) > 1 else None}
                   for k in ("coverage", "accepted_macro_mae_pp", "wrong_stops_5pp", "all_region_macro_mae_pp")}

    def wcsv(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)

    wcsv(out / "v2_rows.csv", rows)
    wcsv(out / "v2_random_gate_rows.csv", random_rows)

    # ---- comparison table: frozen comparators read verbatim ----
    comp = []
    with (ROOT / "claude_u1/results/u1_comparison.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r["policy"] or r["policy"].startswith("image_only"):
                continue
            comp.append({
                "policy": r["policy"], "source": "claude_u1/results/u1_comparison.csv (verbatim; frozen rows originate in results/v1_outer)",
                "coverage": r["coverage"], "n_accepted": r["n_accepted"],
                "all_region_macro_mae_pp": r["all_region_macro_mae_pp"],
                "accepted_macro_mae_pp": r["accepted_macro_mae_pp"],
                "accepted_macro_iou": "", "wrong_stops_5pp": r["wrong_stops_5pp"],
                "n_acquisitions": r["n_acquisitions"], "total_cost_proxy": r["total_cost_proxy"],
            })
    iou_frozen = {}
    with (ROOT / "results/v1_outer/policies_summary.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            iou_frozen[r["policy"]] = r["iou"]
    name_map = {"training_mean": "training_mean", "always_bse_low": "METRIX_fixed_low",
                "always_bse_high": "METRIX_fixed_high", "calibrated_se": "METRIX_se_calibrated",
                "low_dwell_pair": "METRIX_pair", "frozen_METRIX_adaptive_v1": "METRIX_adaptive"}
    for c in comp:
        if c["policy"] in name_map:
            c["accepted_macro_iou"] = iou_frozen.get(name_map[c["policy"]], "")
    labels = {"V2a": "V2a pre-registered: cross-fitted w + D<=0.70 immediate abstention",
              "V2b": "V2b pre-registered: cross-fitted w + inner-selected D gate",
              "V2c": "V2c pre-registered: cross-fitted w + inner-selected |L-S| gate",
              "V2_pair_w": "diagnostic (not a pre-registered variant): cross-fitted w, always accept"}
    for v in VARIANTS + ("V2_pair_w",):
        s = summary[v]
        comp.append({"policy": v, "source": labels[v] + " (computed here, retrospective)",
                     **{k: s[k] for k in ("coverage", "n_accepted", "all_region_macro_mae_pp",
                                          "accepted_macro_mae_pp", "accepted_macro_iou",
                                          "wrong_stops_5pp", "n_acquisitions", "total_cost_proxy")}})
    for v in VARIANTS:
        r = rand[v]
        comp.append({"policy": f"random_gate_matched_{v}_mean20",
                     "source": f"random accept set with same per-fold #accepted as {v}, same predictions, 20 seeds (computed here)",
                     "coverage": r["coverage"]["mean"], "n_accepted": summary[v]["n_accepted"],
                     "all_region_macro_mae_pp": r["all_region_macro_mae_pp"]["mean"],
                     "accepted_macro_mae_pp": r["accepted_macro_mae_pp"]["mean"],
                     "accepted_macro_iou": "", "wrong_stops_5pp": r["wrong_stops_5pp"]["mean"],
                     "n_acquisitions": summary[v]["n_acquisitions"],
                     "total_cost_proxy": summary[v]["total_cost_proxy"]})
    wcsv(out / "v2_comparison.csv", comp)

    per_spec_rows = []
    for v in VARIANTS + ("V2_pair_w",):
        for p in summary[v]["per_specimen"]:
            per_spec_rows.append({"policy": v, **p})
    wcsv(out / "v2_per_specimen.csv", per_spec_rows)

    doc = {
        "method": "METRIX-v2 exploratory family", "status": "RETROSPECTIVE / EXPLORATORY (outer labels previously exposed)",
        "preregistration": "metrix_v2/PREREGISTRATION.md",
        "tolerance_pp": TOL_PP, "folds": folds_meta, "summary": summary,
        "random_gate_matched": rand,
        "sanity_pair_w05_max_abs_diff_vs_frozen_METRIX_pair": pair_max_abs_diff,
        "cost_units": "reliable_sem.v1.view_cost: dwell_s*1e6*pixels, summed over acquired views",
    }
    (out / "v2_summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    print(f"pair w=0.5 max|diff| vs frozen METRIX_pair = {pair_max_abs_diff:.3e}")
    for f in folds_meta:
        print(f"fold {f['outer_fold_held_out']}: w={f['w']} T_b={f['T_b']} k_c={f['k_c']} se_offset={f['se_offset']:.4f}")
    for v in VARIANTS + ("V2_pair_w",):
        s = summary[v]
        print(f"{v:10s} cov={s['coverage']:.3f} allMAE={s['all_region_macro_mae_pp']:.2f} "
              f"accMAE={s['accepted_macro_mae_pp']} wrong={s['wrong_stops_5pp']} cost={s['total_cost_proxy']:.0f}")
    for v in VARIANTS:
        print(f"random_gate_matched_{v}: ", json.dumps(rand[v]))


if __name__ == "__main__":
    main()
