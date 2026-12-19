"""Evaluates the per-fold U-Net ensemble and generates cross-fitted predictions for calibration.

- role=test: ensemble trained on the pair of specimens → ROIs of the held-out (via Replay).
- role=crossfit: ensemble trained on ONE specimen → ROIs of another specimen. For the fold
  with held-out S, only crossfit rows whose specimens (model and ROI) ≠ S are used.
Labels: only for scoring, after predicting.

Usage: python seg/evaluate.py --config subset_v1
Output: results/seg/<config>/{predictions.csv, summary.json}; maps in results/seg/<config>/preds/ (ignored)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reliable_sem.core import Dataset, Replay, iou  # noqa: E402
from seg.common import ROOT, SPECIMENS, VIEWS, Ensemble, train_set_tag  # noqa: E402

TOL = 5.0


def predict_rois(ens, regions, dataset, preds_dir, role, held_out):
    rows = []
    for region in regions:
        replay = Replay(region, dataset.image)
        for view in VIEWS:
            obs = replay.request(view)
            res = ens.predict(obs.image)
            np.savez_compressed(preds_dir / f"{train_set_tag(ens.specimens)}__{region['roi']}__{view}.npz",
                                prob=res.prob, std=res.member_std_map)
            rows.append({"role": role, "held_out": held_out, "model_train_set": train_set_tag(ens.specimens),
                         "roi": region["roi"], "specimen": region["specimen"], "view": view,
                         **{k: v for k, v in res.summary().items() if k != "member_fractions"},
                         "member_fractions": json.dumps([round(f, 5) for f in res.member_fractions]),
                         "_mask": res.prob > 0.5})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="subset_v1")
    a = p.parse_args()
    ds = Dataset(ROOT / "starter/data/processed")
    out = ROOT / "results/seg" / a.config
    preds_dir = out / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # Outer folds
    for held_out, train, test in ds.folds():
        pair = sorted({r["specimen"] for r in train})
        assert held_out not in pair
        ens = Ensemble(a.config, pair)
        rows += predict_rois(ens, test, ds, preds_dir, "test", held_out)
        print(f"test  {held_out:12s} <- {'+'.join(pair)}", flush=True)
    # Cross-fit: model from one specimen U → ROIs of specimen T
    for u, t in itertools.permutations(SPECIMENS, 2):
        ens = Ensemble(a.config, [u])
        rows += predict_rois(ens, [r for r in ds.regions if r["specimen"] == t], ds, preds_dir, "crossfit", None)
        print(f"cross {t:12s} <- {u}", flush=True)
    # Scoring (labels are only read here)
    for r in rows:
        truth = ds.label(r["roi"])
        r["ref_fraction"] = float(truth.mean())
        r["error_pp"] = abs(r["fraction"] - r["ref_fraction"]) * 100
        r["signed_error_pp"] = (r["fraction"] - r["ref_fraction"]) * 100
        r["iou"] = iou(r.pop("_mask"), truth)
    df = pd.DataFrame(rows)
    df.to_csv(out / "predictions.csv", index=False)

    test = df[df.role == "test"]
    per_view = (test.groupby(["view", "specimen"]).error_pp.mean().unstack())
    summary = {
        "config": a.config,
        "test_mae_pp_by_view_macro": per_view.mean(1).round(3).to_dict(),
        "test_mae_pp_by_view_and_specimen": per_view.round(3).to_dict(orient="index"),
        "test_iou_by_view_macro": test.groupby(["view", "specimen"]).iou.mean().unstack().mean(1).round(3).to_dict(),
        "test_within_tol_by_view": test.assign(ok=test.error_pp <= TOL).groupby("view").ok.sum().to_dict(),
    }
    # Uncertainty-error correlation in cross-fit (what can be used for calibration) and in test (diagnostic only)
    for role in ("crossfit", "test"):
        d = df[df.role == role]
        summary[f"spearman_std_vs_error_{role}"] = float(d[["fraction_std", "error_pp"]].corr("spearman").iloc[0, 1])
        summary[f"spearman_uncpx_vs_error_{role}"] = float(d[["uncertain_px", "error_pp"]].corr("spearman").iloc[0, 1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(per_view.round(2).assign(macro=per_view.mean(1).round(2)))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith(("spearman", "test_within", "test_iou"))}, indent=1))


if __name__ == "__main__":
    main()
