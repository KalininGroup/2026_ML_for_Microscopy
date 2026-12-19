"""Negative control on the headline comparison itself.

The planted-truth battery tests the reconstructors. This tests the arithmetic that turns their
output into the claim "15 % better than the best baseline". It recomputes that
arithmetic here rather than calling `summarise.py`, so it checks that the
comparison responds to a worse or better method, not that `summarise.py` and
this file agree. A comparison that has never been watched to fail certifies
nothing, so we re-run the summariser three times on deliberately damaged
input and demand that the headline turns against us each time.

  A. our method replaced by linear interpolation over rows, verbatim
     -> the headline must become a loss on most cells
  B. our errors scaled up by 1.3
     -> a cell survives exactly when its honest margin exceeds 1 - 1/1.3 =
        23.08 %, which is arithmetic, so the set of survivors is predicted
        before the run and must match exactly
  C. our errors scaled down by 0.7
     -> every cell must win, by more than it really does

Exits non-zero if any of the three behaves otherwise.
"""
import os
import sys
import csv
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OURS = "kalman_gated3_bih"
BASELINES = ["row_interp", "biharmonic", "prev_affine", "gp_rows", "spatial_fill"]


def headline(rows, ours_key, scale=1.0):
    """Per (mask, frac) cell: how far our RMSE sits below the best baseline."""
    out = {}
    cells = sorted({(r["mask"], float(r["frac"])) for r in rows})
    for mk, fr in cells:
        sub = [r for r in rows if r["mask"] == mk and float(r["frac"]) == fr]
        def mean_of(meth):
            v = [float(r["nrmse"]) for r in sub if r["method"] == meth]
            return float(np.mean(v)) if v else None
        ours = mean_of(ours_key)
        if ours is None:
            continue
        ours *= scale
        base = [mean_of(b) for b in BASELINES]
        base = [b for b in base if b is not None]
        if not base:
            continue
        out[(mk, fr)] = 100.0 * (min(base) - ours) / min(base)
    return out


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "bench_held.csv"))))
    truth = headline(rows, OURS)
    n = len(truth)
    real = float(np.mean(list(truth.values())))
    print(f"honest headline: ours beats the best baseline by "
          f"{real:.1f} % on average over {n} cells, "
          f"winning {sum(v > 0 for v in truth.values())}/{n}")

    ok = True

    a = headline(rows, "row_interp")
    wins_a = sum(v > 0 for v in a.values())
    pa = wins_a <= n // 2
    ok &= pa
    print(f"A  ours := row_interp          -> wins {wins_a}/{len(a)} cells, "
          f"mean {np.mean(list(a.values())):+.1f} %   {'PASS' if pa else 'FAIL'}")

    scale = 1.3
    cut = 100.0 * (1.0 - 1.0 / scale)
    b = headline(rows, OURS, scale=scale)
    survivors = {k for k, v in b.items() if v > 0}
    predicted = {k for k, v in truth.items() if v > cut}
    pb = survivors == predicted and len(survivors) < n
    ok &= pb
    print(f"B  our errors x {scale}            -> wins {len(survivors)}/{len(b)} "
          f"cells, mean {np.mean(list(b.values())):+.1f} %; predicted survivors "
          f"(honest margin > {cut:.1f} %) = {len(predicted)}, "
          f"sets {'match' if survivors == predicted else 'DIFFER'}   "
          f"{'PASS' if pb else 'FAIL'}")

    c = headline(rows, OURS, scale=0.7)
    wins_c = sum(v > 0 for v in c.values())
    pc = wins_c == len(c) and np.mean(list(c.values())) > real
    ok &= pc
    print(f"C  our errors x 0.7            -> wins {wins_c}/{len(c)} cells, "
          f"mean {np.mean(list(c.values())):+.1f} %   {'PASS' if pc else 'FAIL'}")

    print("gate can fail: YES" if ok else "gate did NOT respond: the headline "
          "comparison is broken")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
