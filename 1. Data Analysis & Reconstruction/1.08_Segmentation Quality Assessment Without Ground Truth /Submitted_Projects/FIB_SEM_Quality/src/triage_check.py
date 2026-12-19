"""Does the score order images for expert review?

The deliverable asked for is a strategy for prioritising datasets or regions
that need an expert. The strategy here is: review the images whose candidates
score lowest. This script tests it against planted truth, so it needs no key
and no proofread mask.

Three questions, all at image level:
  1. does the best candidate's Q predict that candidate's true Dice?
  2. does the mean Q over the four candidates predict the image's mean true
     Dice, i.e. does a low score flag a hard image?
  3. if a reviewer inspects the lowest-scoring quarter of the images, what
     fraction of the genuinely worst quarter do they catch?

    python3 -P src/triage_check.py --scores results/planted_recovhard_scores.csv \
        --truth data/planted/truth_recovhard.csv --out results/triage_hard.json
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from scipy.stats import spearmanr


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tr = {(r["image_id"], r["slot"]): f(r["dice_to_truth"])
          for r in csv.DictReader(open(a.truth))}
    by: dict[str, list] = {}
    for r in csv.DictReader(open(a.scores)):
        by.setdefault(r["image_id"], []).append(r)

    q_top, d_top, q_mean, d_mean, ids = [], [], [], [], []
    for iid, rs in by.items():
        qs = {r["slot"]: f(r["Q"]) for r in rs}
        qs = {k: v for k, v in qs.items() if v == v}
        if len(qs) < 2:
            continue
        top = max(qs, key=lambda s: qs[s])
        ids.append(iid)
        q_top.append(qs[top])
        d_top.append(tr[(iid, top)])
        q_mean.append(float(np.mean(list(qs.values()))))
        d_mean.append(float(np.mean([tr[(iid, s)] for s in qs])))

    n = len(ids)
    k = max(n // 4, 1)
    flagged = set(np.argsort(q_mean)[:k])          # lowest mean Q
    worst = set(np.argsort(d_mean)[:k])            # lowest true mean Dice
    caught = len(flagged & worst)

    rep = {
        "n_images": n,
        "spearman_Qtop_vs_true_dice_of_top": float(spearmanr(q_top, d_top).statistic),
        "spearman_meanQ_vs_mean_true_dice": float(spearmanr(q_mean, d_mean).statistic),
        "review_budget_images": k,
        "worst_quarter_caught": caught,
        "worst_quarter_recall": caught / k,
        "recall_at_random": k / n,
    }
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=2)
    print(f"triage, n={n} images:")
    print(f"  Spearman Q of best candidate vs its true Dice "
          f"rho={rep['spearman_Qtop_vs_true_dice_of_top']:+.3f}")
    print(f"  Spearman mean Q vs image mean true Dice "
          f"rho={rep['spearman_meanQ_vs_mean_true_dice']:+.3f}")
    print(f"  reviewing the lowest-scoring {k} of {n} images catches "
          f"{caught}/{k} = {rep['worst_quarter_recall']:.3f} of the genuinely "
          f"worst {k} (random would catch {rep['recall_at_random']:.3f})")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
