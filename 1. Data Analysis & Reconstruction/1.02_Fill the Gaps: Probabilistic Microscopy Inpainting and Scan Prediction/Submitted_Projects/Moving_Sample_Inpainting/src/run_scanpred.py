"""Scan prediction: which lines to skip in the next frame.

The rows to measure in frame t are chosen using frames t-1 and t-2 only.
Nothing from frame t enters the choice, except in the `oracle` strategy,
which is reported as an upper bound and is not a usable method.

Usage: python -I src/run_scanpred.py dev|held [--stride N]
"""
import os
import sys
import csv
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
IMG = os.path.join(ROOT, "data", "Images")
BUDGETS = [0.10, 0.20, 0.33, 0.50]       # fraction of the 200 rows measured


def rows_regular(h, k, rng, score=None):
    idx = np.linspace(0, h - 1, k).round().astype(int)
    return np.unique(idx)


def rows_random(h, k, rng, score=None):
    return rng.choice(h, k, replace=False)


def rows_motion_topk(h, k, rng, score=None):
    return np.argsort(-score)[:k]


def rows_hybrid(h, k, rng, score=None):
    """Half the budget on an even skeleton, the rest on the rows that changed
    most between the two previous frames, with a minimum separation so the
    extra lines are not spent inside one busy band."""
    k_sk = max(2, k // 2)
    sel = set(np.linspace(0, h - 1, k_sk).round().astype(int).tolist())
    order = np.argsort(-score)
    for r in order:
        if len(sel) >= k:
            break
        if min((abs(r - s) for s in sel), default=99) >= 2:
            sel.add(int(r))
    for r in order:                      # top up if the separation blocked us
        if len(sel) >= k:
            break
        sel.add(int(r))
    return np.array(sorted(sel))


def rows_greedy_gap(h, k, rng, score=None):
    """Greedy: repeatedly add the row that most reduces the score-weighted
    distance to the nearest measured row. A coverage rule, not a copy of the
    motion map."""
    sel = [0, h - 1]
    w = score / max(score.sum(), 1e-12)
    while len(sel) < k:
        s = np.array(sorted(sel))
        d = np.min(np.abs(np.arange(h)[:, None] - s[None, :]), axis=1)
        gain = w * d
        cand = int(np.argmax(gain))
        if cand in sel:
            break
        sel.append(cand)
    return np.array(sorted(sel))


def rows_density(h, k, score, gamma):
    """Place the measured lines at equal quantiles of cumsum(score**gamma).

    gamma = 0 is exactly even spacing, so the strategy degrades gracefully to
    the baseline when the guidance signal is worthless. The score is the row
    mean of the uncertainty model's two data-driven factors, motion between the
    two previous frames and local roughness of the previous frame.
    """
    w = np.power(np.maximum(score, 1e-12), gamma)
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    targets = (np.arange(k) + 0.5) / k
    sel = sorted(set(int(np.searchsorted(cdf, t)) for t in targets))
    sel = [min(max(r, 0), h - 1) for r in sel]
    sel = sorted(set(sel))
    i = 0
    while len(sel) < k and i < h:
        if i not in sel:
            sel.append(i)
            sel = sorted(set(sel))
        i += 1
    return np.array(sel[:k])


STRATEGIES = {
    "regular": rows_regular,
    "random": rows_random,
    "motion_topk": rows_motion_topk,
    "hybrid": rows_hybrid,
    "greedy_gap": rows_greedy_gap,
}
GAMMAS = [0.25, 0.5, 1.0]


def one_triplet(args):
    ti, day, p0, p1, p2, split, seed = args
    rng = np.random.default_rng(seed)
    out = []
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    h = f2.shape[0]
    sd = float(f2.std())
    # the only guidance signal, computed from past frames alone
    # the guidance signal: the uncertainty model's two data-driven factors,
    # both computable from the two previous frames alone
    mo = C.motion_proxy(f1, f0)
    ro = C.local_roughness(f1, np.ones(f1.shape, bool))
    sig_rows = (np.log1p(1e4 * mo) + np.log1p(1e4 * ro)).mean(axis=1)
    sig_rows = sig_rows - sig_rows.min() + 1e-6
    score = C.motion_proxy(f1, f0).mean(axis=1)
    score = score - score.min() + 1e-6
    # oracle guidance: how much frame t actually differs from its prior
    aa, bb = C.fit_affine(f1, f2, np.ones(f2.shape, bool))
    oracle_score = np.abs(f2 - (aa * f1 + bb)).mean(axis=1)
    for b in BUDGETS:
        k = max(3, int(round(h * b)))
        plans = {name: fn(h, k, rng, score) for name, fn in STRATEGIES.items()}
        plans["oracle_hybrid"] = rows_hybrid(h, k, rng, oracle_score)
        for gm in GAMMAS:
            plans[f"sigma_density_g{gm}"] = rows_density(h, k, sig_rows, gm)
        for name, keep in plans.items():
            miss = np.ones(f2.shape, bool)
            miss[keep] = False
            rec, info = C.recon_kalman_gated(f2, miss, f1, prev2=f0)
            m = C.metrics(f2, rec, miss)
            out.append(dict(split=split, session=day, triplet=ti,
                            budget=b, n_rows=int(len(keep)),
                            strategy=name, nrmse=m["rmse"] / sd,
                            gate_w=info["w"], **m))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "held"])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    seqs = C.index_sequences(IMG)
    sessions = C.DEV_SESSIONS if a.split == "dev" else C.HELD_SESSIONS
    trips = C.triplets(seqs, sessions)[::a.stride]
    print(f"{a.split}: {len(trips)} triplets")
    t0 = time.time()
    work = [(ti, d, p0, p1, p2, a.split, 11 + 1000 * ti)
            for ti, (d, p0, p1, p2) in enumerate(trips)]
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            out = [r for rr in pool.map(one_triplet, work, chunksize=1) for r in rr]
    else:
        out = [r for rr in map(one_triplet, work) for r in rr]
    print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
    keys = ["split", "session", "triplet", "budget", "n_rows", "strategy",
            "n", "mse", "rmse", "nrmse", "psnr", "ssim", "r", "gate_w"]
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"scanpred_{a.split}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in out:
            wr.writerow(r)
    print(f"  wrote results/scanpred_{a.split}.csv rows={len(out)}")


if __name__ == "__main__":
    main()
