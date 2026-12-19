# /// script
# requires-python = "==3.12.*"
# dependencies = ["nanosurf==2.0.7", "numpy>=2.3,<2.6", "scipy==1.18.1", "h5py==3.16.0"]
# ///
"""Baseline ladder on the DEVELOPMENT rows 0-69 only (Forward scan, 7 tests of 10 rows, 5-row gap).
Every rung is scored on the same curves with the same scorer. Rows 75-99 are never loaded here.

    uv run ladder/ladder.py            writes ladder/ladder.txt and results/ladder_rows.csv.gz  (about 3 minutes)

Rungs, from nothing to the final method, 15 of 150 points:
  mean curve          the average of the calibration curves; the kept samples are copied in, the rest is the average
  mean + lines        the average curve plus straight lines through the kept samples' difference to it
  straight lines      the baseline of the whole project (even points)
  cubic spline        scipy CubicSpline through the same even points (baseline/t114_reconstruct.py)
  learned, even       the final model a/a.py (8-part mixture) with even points
  learned, chosen     the final method a/a1 (same model, points chosen by a/a.py positions)"""
import csv, gzip, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "2")
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT / d) for d in ("common", "a")]
import numpy as np
from scipy.interpolate import CubicSpline
import a
import score114 as S

RUNGS = ["mean curve", "mean + lines", "straight lines", "cubic spline", "learned, even points", "learned, chosen points"]


def lin(Y, i): return np.stack([np.interp(np.arange(S.N), i, y) for y in Y])


def rungs(train, test, m):
    ev = S.uniform(m); out = {}; mu = train.mean(0)
    Y = test[:, ev]
    R = np.tile(mu, (len(test), 1)); R[:, ev] = Y; out[RUNGS[0]] = R
    out[RUNGS[1]] = mu + lin(Y - mu[ev], ev)
    out[RUNGS[2]] = lin(Y, ev)
    out[RUNGS[3]] = CubicSpline(ev, Y, axis=1)(np.arange(S.N))
    out[RUNGS[4]] = np.asarray(a.fit_predict(train, Y.copy(), ev))
    ch = np.sort(np.asarray(a.positions(m, train)))
    out[RUNGS[5]] = np.asarray(a.fit_predict(train, test[:, ch].copy(), ch))
    return {k: S.errors(v, test) for k, v in out.items()}


def main():
    t = time.time(); F, r = S.curves("Forward", "dev")
    assert r.max() < 70 and len(F) == 7000, "development rows 0-69 only"
    rows = {}; fold = np.concatenate([r[r // 10 == k] * 0 + k for k in range(7)])
    txt = ["Baseline ladder, DEVELOPMENT rows 0-69, Forward scan, 7 tests of 10 rows with 5 rows left out on each side. Median error, % of each curve's range."]
    for m in (8, 15, 38):
        parts = [rungs(F[(r < 10 * k - 5) | (r >= 10 * k + 15)], F[r // 10 == k], m) for k in range(7)]
        E = {n: {q: np.concatenate([p[n][q] for p in parts]) for q in ("rmse", "peak", "adhesion")} for n in RUNGS}
        rows[m] = E
        txt.append(f"\n{m} of 150 points\n  {'rung':26s}{'curve':>8s}{'p95':>8s}{'peak':>8s}{'adhesion':>10s}{'folds better than lines':>26s}")
        base = E["straight lines"]["rmse"]
        for n in RUNGS:
            e = E[n]; fb = sum(np.median(e["rmse"][fold == k]) < np.median(base[fold == k]) for k in range(7))
            txt.append(f"  {n:26s}{np.median(e['rmse']):8.3f}{np.percentile(e['rmse'], 95):8.2f}{np.median(e['peak']):8.3f}{np.median(e['adhesion']):10.3f}{fb:>20d} of 7")
    txt.append(f"\n{time.time() - t:.0f} s")
    (HERE / "ladder.txt").write_text("\n".join(txt) + "\n"); print("\n".join(txt))
    with gzip.open(ROOT / "results/ladder_rows.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(["points", "curve_index", "fold", "rung", "rmse", "peak", "adhesion"])
        for m, E in rows.items():
            for n in RUNGS:
                for j in range(len(F)): w.writerow([m, j, int(fold[j]), n, f"{E[n]['rmse'][j]:.4f}", f"{E[n]['peak'][j]:.4f}", f"{E[n]['adhesion'][j]:.4f}"])


if __name__ == "__main__":
    main()
