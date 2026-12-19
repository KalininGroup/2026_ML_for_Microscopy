"""Evaluate frozen ranks by acquisition batch. Never import this from quality.py."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from viewer_data import TIE_POLICY, tie_tolerance


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def benchmark(ranking, key):
    groups = defaultdict(list)
    for row in read_csv(ranking):
        groups[row["image_id"]].append(row)
    answers = read_csv(key)
    if not groups or len(groups) != len(answers) or set(groups) != {a["image_id"] for a in answers}:
        raise ValueError("Expected matching IDs for the complete evaluation set")
    methods = ("peer", "edge", "starter", "contrast", "shape", "score")
    results = []
    for a in answers:
        rows = groups[a["image_id"]]
        if sorted(r["label"] for r in rows) != list("ABCD"):
            raise ValueError("Missing or repeated slot")
        target, = [i for i, r in enumerate(rows) if a[r["label"]] == "proofread"]
        one = dict(batch=rows[0]["batch"], bits=rows[0]["bits"])
        for m in methods:
            s = np.array([float(r[m]) for r in rows])
            if not np.isfinite(s).all():
                raise ValueError("Non-finite score")
            tol = tie_tolerance(m) if rows[0].get('tie_policy') == TIE_POLICY else 0.
            one[m] = (int((s >= s[target]-tol).sum()), int((s >= s.max()-tol).sum() > 1))
        results.append(one)
    print("Unique first / guaranteed top two / first-place ties / n")
    for m in methods:
        rank, ties = np.array([r[m] for r in results]).T
        print(m, sum(rank == 1), sum(rank <= 2), sum(ties), len(rank))
    for col in ("batch", "bits"):
        for v in sorted({r[col] for r in results}):
            sub = [r for r in results if r[col] == v]
            print(v, "peer, starter, new, n:", *(sum(r[m][0] == 1 for r in sub)
                  for m in ("peer","starter","score")), len(sub))
    before, after = [np.array([r[m][0] == 1 for r in results]) for m in ("peer","score")]
    wins, losses = int(sum(after & ~before)), int(sum(before & ~after))
    print("vs peer: gains", wins, "losses", losses, "paired exact p (exploratory)",
          binomtest(wins, wins+losses).pvalue if wins+losses else 1.)
    return wins, losses


if __name__ == "__main__":
    benchmark(*sys.argv[1:])
