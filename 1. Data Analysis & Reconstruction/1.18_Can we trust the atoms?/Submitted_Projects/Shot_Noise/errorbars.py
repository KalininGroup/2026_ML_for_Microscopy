"""Per-atom position error bars: physics budget + split-conformal calibration.

sigma_total^2 = sigma_CRLB^2 + sigma_sys^2
  sigma_CRLB  shot-noise limit of each column (Fisher information of the fit)
  sigma_sys   model/label floor, measured on the noiseless validation images
Radius r_p = q_p * sigma_total, where q_p is the split-conformal quantile of
err / sigma_total on validation columns, so P(err <= r_p) >= p marginally on
exchangeable data. Calibrated on validation, applied unchanged to test.

Usage: python errorbars.py VAL_DIR TEST_DIR [EXPERIMENTAL_DIR]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = (0.68, 0.95)


def load(d):
    C = pd.read_csv(Path(d) / "mle_columns.csv")
    ok = np.isfinite(C.sigma_crlb) & (C.sigma_crlb < 2)
    return C[ok].copy(), float((~ok).mean())


def calibrate(V):
    cal = {}
    for m, d in V.groupby("method"):
        z0 = d[d.noise_level == "noise-00"]
        ssys = float(np.sqrt((z0.err_after**2).mean() / 2))
        st = np.sqrt(d.sigma_crlb**2 + ssys**2)
        score = np.sort((d.err_after / st).to_numpy())
        n = len(score)
        q = {p: float(score[min(n - 1, int(np.ceil((n + 1) * p)) - 1)]) for p in LEVELS}
        cal[m] = {"sigma_sys": ssys, **{f"q{int(p*100)}": q[p] for p in LEVELS}}
    return cal


def coverage(T, cal):
    rows = []
    for m, d in T.groupby("method"):
        c = cal[m]
        st = np.sqrt(d.sigma_crlb**2 + c["sigma_sys"] ** 2)
        for lvl, g in d.assign(st=st).groupby("noise_level"):
            rows.append({"method": m, "noise_level": lvl, "n": len(g),
                         "err_mean": g.err_after.mean(), "err_before": g.err_before.mean(),
                         "radius95_median": float(np.median(c["q95"] * g.st)),
                         "cov68": float((g.err_after <= c["q68"] * g.st).mean()),
                         "cov95": float((g.err_after <= c["q95"] * g.st).mean())})
        allc = d.assign(st=st)
        rows.append({"method": m, "noise_level": "ALL", "n": len(allc),
                     "err_mean": allc.err_after.mean(), "err_before": allc.err_before.mean(),
                     "radius95_median": float(np.median(c["q95"] * allc.st)),
                     "cov68": float((allc.err_after <= c["q68"] * allc.st).mean()),
                     "cov95": float((allc.err_after <= c["q95"] * allc.st).mean())})
    return pd.DataFrame(rows)


def main(val_dir, test_dir, exp_dir=None):
    V, _ = load(val_dir)
    cal = calibrate(V)
    print("calibration:", json.dumps(cal, indent=1))
    T, bad = load(test_dir)
    print(f"degenerate fits excluded on test: {bad:.4f}")
    res = coverage(T, cal)
    print(res.round(3).to_string(index=False))
    res.to_csv(Path(test_dir) / "errorbar_coverage.csv", index=False)
    (Path(test_dir) / "errorbar_calibration.json").write_text(json.dumps(cal, indent=1))
    if exp_dir:
        E, _ = load(exp_dir)
        print("experimental (labels as reference):")
        print(coverage(E, cal).round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
