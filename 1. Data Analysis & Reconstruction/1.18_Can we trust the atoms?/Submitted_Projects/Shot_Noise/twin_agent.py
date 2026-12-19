"""Trust-driven acquisition agent on the digital twin (see twin_study.py).

Task given to the instrument: "locate 90% of atom columns to within r*
(each at 95% confidence) and confirm every column at 5 sigma, with as little
dose as possible."

Policy (trust agent): acquire low-dose frames; at check-ins, fit the running
mean and compute each column's 95% error ellipse from repeat-frame noise
(sandwich covariance). Stop when the 90th percentile of the ellipse major
radius is <= r* and every detection has z >= 5; else keep acquiring (budget cap).
Baselines: the same agent using naive single-image error bars, and fixed plans.

Verification uses the truth positions, never seen by any policy: success if
>= 95% of true columns are found and >= 90% lie within r* of the fitted position.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import twin_study as T  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402

CHECKINS = (3, 4, 6, 8, 11, 16, 22, 32, 45, 64)
PIXEL_A = 0.2232142857  # TEM-view STO field: 5 nm / 224 px


def r95_major(cov):
    lam = np.linalg.eigvalsh(cov)[:, -1]
    return np.sqrt(T.CHI2_95 * np.maximum(lam, 0))


def verify(xy, truth, r_star):
    pairs, _ = match_coordinates(xy, truth, 1.5)
    if not len(pairs):
        return 0.0, 0.0
    e = np.hypot(*(xy[pairs[:, 0]] - truth[pairs[:, 1]]).T)
    found = len(pairs) / len(truth)
    within = (e <= r_star).sum() / len(truth)
    return found, within


def run_policy(I0n, truth, c, r_star, policy, rng, fixed_n=None, max_n=64):
    F = T.frames(I0n, c, max_n, CORRELATED, rng)
    plan = [fixed_n] if fixed_n else [k for k in CHECKINS if k <= max_n]
    for k in plan:
        r = T.analyse(F[:k])
        cov = r["cov_rep"] if policy == "trust" else r["cov_naive"]
        r95 = r95_major(cov)
        ok = np.quantile(r95, 0.90) <= r_star and (r["z"] >= 5).all()
        if fixed_n or ok or k == plan[-1]:
            found, within = verify(r["xy"], truth, r_star)
            return {"policy": policy if not fixed_n else f"fixed{fixed_n}", "frames": k,
                    "total_counts_per_px": k * c, "claimed_ok": bool(ok),
                    "claimed_r95_p90_px": float(np.quantile(r95, 0.90)),
                    "found": found, "within_r_star": within,
                    "success": bool(found >= 0.95 and within >= 0.90)}


CORRELATED = True


def main(c=1.0, r_star_A=0.04, reps=8, seed=1, correlated=True):
    global CORRELATED
    CORRELATED = correlated
    r_star = r_star_A / PIXEL_A
    I0n = T.load_truth_image()
    truth = T.truth_positions(I0n, correlated)
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(reps):
        for pol in ("trust", "naive"):
            rows.append({**run_policy(I0n, truth, c, r_star, pol, rng), "rep": rep})
        for n in (4, 16, 64):
            rows.append({**run_policy(I0n, truth, c, r_star, "fixed", rng, fixed_n=n), "rep": rep})
    df = pd.DataFrame(rows)
    df["correlated"] = correlated
    df["r_star_A"] = r_star_A
    df["counts_per_px_per_frame"] = c
    return df


if __name__ == "__main__":
    out = T.ROOT / "out" / "twin"
    out.mkdir(parents=True, exist_ok=True)
    dfs = [main(correlated=True), main(correlated=False, seed=2)]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out / "agent.csv", index=False)
    s = df.groupby(["correlated", "policy"]).agg(frames=("frames", "mean"), claimed_ok=("claimed_ok", "mean"),
                                                 found=("found", "mean"), within=("within_r_star", "mean"),
                                                 success=("success", "mean"))
    print(s.round(3).to_string())
