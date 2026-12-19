"""Selective acceptance with a certified failure-rate bound.

Calibrate on the validation split, apply unchanged to test.
Rule: accept an image if its confidence >= tau. tau is chosen by fixed-sequence
testing (Learn-then-Test style): scan tau from strict to loose and keep going
while the one-sided Clopper-Pearson upper bound (level 1 - delta) on the
failure rate among accepted images is <= alpha. Stops at the first violation,
so scanning does not inflate the error.

Images of one base scene (12 noise variants) are not independent, so the bound
counts scenes, not images: n = accepted scenes, k = failures scaled to that n.
This is conservative.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

Z_CRIT = 5.0


def cp_upper(k, n, delta):
    return 1.0 if n == 0 else (1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k)))


def image_table(feat_dir):
    I = pd.read_csv(Path(feat_dir) / "features_images.csv")
    D = pd.read_csv(Path(feat_dir) / "features_detections.csv")
    conf = D.groupby(["image_id", "method"]).z.apply(lambda z: float((z > Z_CRIT).mean())).rename("trust_conf")
    I = I.merge(conf.reset_index(), on=["image_id", "method"], how="left").fillna({"trust_conf": 0.0})
    # z-filtered raw: recompute F1 from the detection table
    R = D[D.method == "raw"].assign(keep=lambda d: d.z > Z_CRIT)
    agg = R.groupby("image_id").apply(
        lambda d: pd.Series({"tp": int((d.keep & d.is_tp).sum()), "fp": int((d.keep & ~d.is_tp).sum())}),
        include_groups=False,
    ).reset_index()
    rz = I[I.method == "raw"][["image_id", "group_id", "noise_level", "n_true", "starter_conf", "trust_conf"]].merge(agg, on="image_id", how="left").fillna({"tp": 0, "fp": 0})
    rz["fn"] = rz.n_true - rz.tp
    rz["f1"] = 2 * rz.tp / (2 * rz.tp + rz.fp + rz.fn)
    rz["method"] = "raw_zfilter"
    cols = ["image_id", "group_id", "noise_level", "method", "f1", "starter_conf", "trust_conf"]
    return pd.concat([I[cols], rz[cols]], ignore_index=True)


def calibrate(df, score, alpha, delta=0.1, min_f1=0.8, grid=np.arange(0.20, 1.0001, 0.05)):
    """Fixed sequence over a pre-set coverage grid (20%, 25%, ... 100%)."""
    d = df.sort_values(score, ascending=False)
    taus = [d[score].quantile(1 - c) for c in grid]
    best = None
    for tau in taus:
        acc = d[d[score] >= tau]
        n_scenes = acc.group_id.nunique()
        rate = float((acc.f1 < min_f1).mean())
        ub = cp_upper(int(round(rate * n_scenes)), n_scenes, delta)
        if ub > alpha:
            break
        best = (tau, ub)
    return best


def apply(df, score, cal, min_f1=0.8):
    if cal is None:
        return {"tau": None, "certified_ub": float("nan"), "coverage": 0.0, "fail_rate": float("nan"), "yield": 0.0}
    tau, ub = cal
    acc = df[score] >= tau
    fail = df.f1 < min_f1
    return {
        "tau": round(float(tau), 4),
        "certified_ub": round(ub, 4),
        "coverage": float(acc.mean()),
        "fail_rate": float(fail[acc].mean()) if acc.any() else float("nan"),
        "yield": float((acc & ~fail).mean()),
    }


def main(val_dir, test_dir, alphas=(0.10, 0.05), delta=0.1):
    V, T = image_table(val_dir), image_table(test_dir)
    rows = []
    for method in ["raw", "raw_zfilter", "gaussian"]:
        v, t = V[V.method == method], T[T.method == method]
        for score in ["starter_conf", "trust_conf"]:
            for alpha in alphas:
                cal = calibrate(v, score, alpha, delta)
                rows.append({"method": method, "score": score, "alpha": alpha,
                             **{f"val_{k}": val for k, val in apply(v, score, cal).items() if k in ("coverage", "fail_rate")},
                             **apply(t, score, cal)})
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    res = main(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3:
        res.to_csv(sys.argv[3], index=False)
