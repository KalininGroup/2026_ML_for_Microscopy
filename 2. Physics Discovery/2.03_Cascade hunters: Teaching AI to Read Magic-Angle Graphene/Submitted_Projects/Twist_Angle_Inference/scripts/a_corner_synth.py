"""Corner test: does heavy calibration-type distortion push synthetic fits into the real-data corner?
Lab log entries 49-50.

    PYTHONPATH=src python scripts/a_corner_synth.py [--per-cell 40] [--seed 9701]

Real fits on the common |V_b| <= 40 mV window pile into theta 1.06-1.08, eps 9-10, w0/w1 0.7 (12 of
15, entry 41). Entry 48 found that miscalibrated / mixed distortions at x6 nominal reach real-data r*.
Here: fresh pseudo-experiments (organisers' forward model, cascades uniform over all 86, grid
wong2020-low, max_nu_gap 0.151, jitter 0.7-1.3) at x4 and x6 for the miscalibrated and mixed
profiles, cropped to |V_b| <= 40 mV (primary) and also fitted on the full window (secondary), scored
with the submission pipeline's matcher (C's CascadeMatcher defaults, infer_diagnostics). Rules in
entry 49.
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, Grid
from ch_team.inference import CascadeMatcher, NoFitError, theory_index

LEVELS = (4.0, 6.0)
PROFILE_NAMES = ("miscalibrated", "mixed")
E_MAX = 40.0


def in_corner(theta, eps, w0w1):
    return 1.06 - 1e-9 <= theta <= 1.08 + 1e-9 and 9 - 1e-9 <= eps <= 10 + 1e-9 and np.isclose(w0w1, 0.7)


def crop(pe):
    rows = np.abs(np.asarray(pe["bias"], float)) <= E_MAX + 1e-9
    return dict(bias=pe["bias"][rows], gate=pe["gate"], didv=pe["didv"][rows], current=pe["current"][rows])


def draw(per_cell, seed):
    idx = theory_index()
    names = [r["name"] for r in idx]
    meta = {r["name"]: (float(r["theta"]), float(r["eps"]), float(r["w0w1"])) for r in idx}
    grid, out = Grid.like("wong2020-low"), []
    for li, lev in enumerate(LEVELS):
        for pi, prof in enumerate(PROFILE_NAMES):
            rng = np.random.default_rng(seed + 101 * li + 17 * pi)
            for _ in range(per_cell):
                name = names[rng.integers(len(names))]
                p = params_for(PROFILES[prof], lev, rng, jitter=(0.7, 1.3))
                pe = make_pseudo(ch.load_theory(name), p, grid, rng, max_nu_gap=0.151, noise=True)
                out.append(({k: np.asarray(pe[k]) for k in ("bias", "gate", "didv", "current")}, meta[name], lev, prof))
    return out


def fit(M, pe, truth):
    try:
        pr, _, _ = M.infer_diagnostics(pe)
    except NoFitError:
        return None
    th, ep, w = truth
    near = abs(pr.theta - th) <= 0.02 + 1e-9 and abs(pr.eps - ep) <= 1 + 1e-9 and np.isclose(pr.w0w1, w)
    return dict(pred=(pr.theta, pr.eps, pr.w0w1), near=bool(near), corner=in_corner(pr.theta, pr.eps, pr.w0w1))


def summarise(label, rows):
    """rows: list of (truth, level, profile, fit-or-None)."""
    print(f"\n== {label}")
    print("level  profile        n  near  misses  misses->corner  all->corner  mean d_eps(miss)  mean d_w0w1(miss)")
    pooled = []
    for lev in LEVELS:
        for prof in PROFILE_NAMES:
            sel = [(t, f) for t, l, p, f in rows if l == lev and p == prof and not in_corner(*t)]
            fits = [(t, f) for t, f in sel if f is not None]
            miss = [(t, f) for t, f in fits if not f["near"]]
            nofit = len(sel) - len(fits)
            mc = sum(f["corner"] for _, f in miss)
            ac = sum(f["corner"] for _, f in fits)
            de = np.mean([f["pred"][1] - t[1] for t, f in miss]) if miss else float("nan")
            dw = np.mean([f["pred"][2] - t[2] for t, f in miss]) if miss else float("nan")
            print(f"x{lev:<4.0f} {prof:<13} {len(sel):3d}  {np.mean([f['near'] for _, f in fits]) if fits else float('nan'):4.2f}  "
                  f"{len(miss):6d}  {mc:3d} ({mc / len(miss) if miss else float('nan'):.2f})      "
                  f"{ac / len(fits) if fits else float('nan'):.2f}        {de:+6.2f}            {dw:+6.3f}"
                  + (f"   [{nofit} no fit]" if nofit else ""))
            if lev == 6.0:
                pooled += miss
    n, k = len(pooled), sum(f["corner"] for _, f in pooled)
    return n, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=40)
    ap.add_argument("--seed", type=int, default=9701)
    a = ap.parse_args()
    t0 = time.time()
    M = CascadeMatcher()
    items = draw(a.per_cell, a.seed)
    n_corner_truth = sum(in_corner(*t) for _, t, _, _ in items)
    print(f"{len(items)} items, seed {a.seed}; {n_corner_truth} with truth in the corner (excluded)  [{time.time() - t0:.0f} s]", flush=True)
    rows40 = [(t, l, p, fit(M, crop(pe), t)) for pe, t, l, p in items]
    print(f"40 mV fits done  [{time.time() - t0:.0f} s]", flush=True)
    rowsfull = [(t, l, p, fit(M, pe, t)) for pe, t, l, p in items]
    print(f"full-window fits done  [{time.time() - t0:.0f} s]", flush=True)
    n40, k40 = summarise("PRIMARY: |V_b| <= 40 mV (as the real-data corner, entry 41)", rows40)
    nf, kf = summarise("SECONDARY: full window", rowsfull)
    print(f"\nPrimary statistic (x6, both profiles pooled, misses only): {k40}/{n40} misses land in the corner"
          + (f" = {k40 / n40:.2f}" if n40 else ""))
    if n40 < 10:
        verdict = "INCONCLUSIVE (fewer than 10 misses)"
    elif k40 / n40 >= 0.5:
        verdict = "CORNER REPRODUCED"
    elif k40 / n40 <= 0.15:
        verdict = "CORNER NOT REPRODUCED"
    else:
        verdict = "AMBIGUOUS"
    print(f"VERDICT (entry 49 rules): {verdict}")
    print(f"Secondary (full window, x6 pooled misses): {kf}/{nf}" + (f" = {kf / nf:.2f}" if nf else ""))


if __name__ == "__main__":
    main()
