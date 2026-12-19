"""Component ablation against planted truth. Reads no key.

For Q and for each component and the consensus secondary, report top-1 at
naming the proofread mask, pairwise accuracy, and the rank correlation of the
score with Dice to planted truth over the model candidates.

    python3 -P src/component_table.py --scores results/planted_recovhard_scores.csv \
        --truth data/planted/truth_recovhard.csv --out results/component_table.csv
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.stats import spearmanr

COLS = ["Q", "bge", "cnr", "rca", "shp", "cons"]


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

    tr = {(r["image_id"], r["slot"]): r for r in csv.DictReader(open(a.truth))}
    by: dict[str, list] = {}
    for r in csv.DictReader(open(a.scores)):
        by.setdefault(r["image_id"], []).append(r)

    rows = []
    for col in COLS:
        hits = pairs = pwin = 0
        qv, dv = [], []
        n = 0
        for iid, rs in by.items():
            qs = {r["slot"]: f(r[col]) for r in rs}
            if any(v != v for v in qs.values()) or len(qs) != 4:
                continue
            pf = [s for s in qs if tr[(iid, s)]["role"] == "proofread"]
            if len(pf) != 1:
                continue
            pf = pf[0]
            n += 1
            best = max(qs.values())
            top = [s for s in qs if qs[s] == best]
            hits += (1.0 / len(top)) if pf in top else 0.0
            for s in qs:
                if s != pf:
                    pairs += 1
                    pwin += 1.0 if qs[pf] > qs[s] else (0.5 if qs[pf] == qs[s] else 0.0)
                if tr[(iid, s)]["role"] != "proofread":
                    qv.append(qs[s])
                    dv.append(f(tr[(iid, s)]["dice_to_truth"]))
        rows.append({
            "score": col, "n_images": n, "top1": round(hits / n, 4) if n else "",
            "n_pairs": pairs,
            "pairwise": round(pwin / pairs, 4) if pairs else "",
            "spearman_vs_dice_to_planted_truth":
                round(float(spearmanr(qv, dv).statistic), 4) if len(qv) > 2 else "",
            "n_model_candidates": len(qv),
        })

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'score':6s} {'top-1':>7s} {'pairwise':>9s} {'rho vs true Dice':>18s}")
    for r in rows:
        print(f"{r['score']:6s} {r['top1']:>7} {r['pairwise']:>9} "
              f"{r['spearman_vs_dice_to_planted_truth']:>18}   n={r['n_images']} "
              f"images, {r['n_model_candidates']} model candidates")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
