"""Variants of the combination rule, evaluated against the key.

Every row here except the first was evaluated AFTER the key was opened. They
are reported as hypotheses for the organisers' held-back 169 images, not as
validated results. The first row is the frozen method and is the result.

The "rank-normalised" rows are what the written plan of 19:33 specified (team
log P-009: "a fixed, equal-weight mean of rank-normalised components"). The
code averaged the raw component values instead. The mismatch was found and
logged at 20:14, before the key was opened (log P-043), but these numbers were
measured after it.

    python3 -P src/real_variants.py --scores results/real_scores.csv \
        --key <key.csv> --out results/real_variants.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import math

import numpy as np
from scipy.stats import rankdata

VARIANTS = [
    ("frozen Q: mean of raw components", ("bge", "cnr", "rca", "shp"), False, "frozen"),
    ("plan wording: within-image rank-normalised", ("bge", "cnr", "rca", "shp"), True, "post-hoc"),
    ("rank-normalised without shp", ("bge", "cnr", "rca"), True, "post-hoc"),
    ("rank-normalised, cnr+rca", ("cnr", "rca"), True, "post-hoc"),
    ("raw mean, cnr+rca", ("cnr", "rca"), False, "post-hoc"),
    ("cnr alone", ("cnr",), False, "post-hoc"),
    ("rca alone", ("rca",), False, "post-hoc"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    key = {}
    for r in csv.DictReader(open(a.key)):
        for s in "ABCD":
            key[(r["image_id"], s)] = r[s]
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(a.scores)):
        by[r["image_id"]].append(r)
    n = len(by)
    se = math.sqrt(0.25 * 0.75 / n)

    out = []
    for label, comps, ranknorm, status in VARIANTS:
        hits = pwin = pairs = 0
        ranks = []
        for iid, rs in by.items():
            slots = [r["slot"] for r in rs]
            mat = np.array([[float(r[c]) for c in comps] for r in rs])
            if ranknorm:
                sc = np.apply_along_axis(
                    lambda v: rankdata(v) / len(v), 0, mat).mean(axis=1)
            else:
                sc = mat.mean(axis=1)
            q = dict(zip(slots, sc))
            pf = [s for s in q if key[(iid, s)] == "proofread"]
            if len(pf) != 1:
                continue
            pf = pf[0]
            hits += int(max(q, key=lambda s: q[s]) == pf)
            ranks.append(sum(1 for s in q if q[s] > q[pf]) + 1)
            for s in q:
                if s != pf:
                    pairs += 1
                    pwin += int(q[pf] > q[s])
        out.append({"variant": label, "status": status,
                    "components": "+".join(comps),
                    "rank_normalised_within_image": ranknorm,
                    "n_images": n, "top1": round(hits / n, 4),
                    "z_vs_chance": round((hits / n - 0.25) / se, 2),
                    "n_pairs": pairs, "pairwise": round(pwin / pairs, 4),
                    "mean_rank_of_proofread": round(float(np.mean(ranks)), 3)})

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'variant':44s} {'status':9s} {'top-1':>7s} {'z':>6s} "
          f"{'pairwise':>9s} {'mean rank':>10s}")
    for r in out:
        print(f"{r['variant']:44s} {r['status']:9s} {r['top1']:7.3f} "
              f"{r['z_vs_chance']:+6.2f} {r['pairwise']:9.3f} "
              f"{r['mean_rank_of_proofread']:10.2f}")
    print(f"n = {n} images, {out[0]['n_pairs']} pairs. "
          f"Chance top-1 0.250, standard error {se:.4f}.")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
