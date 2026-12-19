"""Stress test beyond the organisers' hard level: where does the Task 2 pipeline break? Lab log entries 47-48.

    PYTHONPATH=src python scripts/a_stress_synth.py [--per-cell 20] [--seed 9601]

Fresh pseudo-experiments from the organisers' forward model (cascade_hunters.forward) with every
distortion family of a profile scaled to level x nominal: 2 (the organisers' "hard", control), 3, 4
and 6. Cascades drawn uniformly from all 86; grid wong2020-low, max_nu_gap 0.151, jitter 0.7-1.3,
as in ch_team.simulate.draw. Scored with the submission pipeline's matcher (C's CascadeMatcher
defaults, on main) through infer_diagnostics(). Protocol and verdict rules fixed in entry 47.
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, Grid
from ch_team.inference import CascadeMatcher, NoFitError, theory_index

LEVELS = (2.0, 3.0, 4.0, 6.0)
PROFILE_NAMES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
REAL_RSTAR_MAX = 0.65      # highest r* on any real panel (results/real_samples_a.csv, entries 41, 45)


def draw(per_cell, seed):
    names = [r["name"] for r in theory_index()]
    meta = {r["name"]: r for r in theory_index()}
    grid, out = Grid.like("wong2020-low"), []
    for li, lev in enumerate(LEVELS):
        for pi, prof in enumerate(PROFILE_NAMES):
            rng = np.random.default_rng(seed + 101 * li + 17 * pi)
            for _ in range(per_cell):
                name = names[rng.integers(len(names))]
                p = params_for(PROFILES[prof], lev, rng, jitter=(0.7, 1.3))
                pe = make_pseudo(ch.load_theory(name), p, grid, rng, max_nu_gap=0.151, noise=True)
                t = meta[name]
                out.append(({k: pe[k] for k in ("bias", "gate", "didv", "current")},
                            (float(t["theta"]), float(t["eps"]), float(t["w0w1"])), lev, prof))
    return out


def score(pred, truth):
    th, ep, w = truth
    exact = np.isclose(pred.theta, th) and np.isclose(pred.eps, ep) and np.isclose(pred.w0w1, w)
    near = abs(pred.theta - th) <= 0.02 + 1e-9 and abs(pred.eps - ep) <= 1 + 1e-9 and np.isclose(pred.w0w1, w)
    cover = (abs(pred.theta - th) <= 2 * pred.theta_sigma + 1e-9 and abs(pred.eps - ep) <= 2 * pred.eps_sigma + 1e-9
             and abs(pred.w0w1 - w) <= 2 * pred.w0w1_sigma + 1e-9)
    return bool(exact), bool(near), bool(cover)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=9601)
    a = ap.parse_args()
    t0 = time.time()
    M = CascadeMatcher()
    items = draw(a.per_cell, a.seed)
    print(f"{len(items)} items ({a.per_cell} per cell), seed {a.seed}  [{time.time() - t0:.0f} s]", flush=True)
    res = {}
    for pe, truth, lev, prof in items:
        try:
            pred, _, diag = M.infer_diagnostics(pe)
            ex, nr, cv = score(pred, truth)
            r = diag["r_star"]
        except NoFitError:
            ex, nr, cv, r = False, False, False, float("nan")
        res.setdefault((lev, prof), []).append((ex, nr, cv, r))
    print(f"scored  [{time.time() - t0:.0f} s]\n")
    print("level  profile        n  exact  near  cover2s  median r*  min r*")
    breaks, overconf, nuisance_reaches_real = {}, [], []
    for lev in LEVELS:
        for prof in PROFILE_NAMES:
            v = np.array(res[(lev, prof)], float)
            ex, nr, cv = v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()
            med, mn = np.nanmedian(v[:, 3]), np.nanmin(v[:, 3])
            print(f"x{lev:<4.0f} {prof:<13} {len(v):3d}  {ex:5.2f}  {nr:4.2f}  {cv:7.2f}  {med:9.3f}  {mn:6.3f}")
            if nr < 0.90 and prof not in breaks:
                breaks[prof] = lev
            if cv < 0.90:
                overconf.append(f"x{lev:.0f} {prof}")
            if med <= REAL_RSTAR_MAX:
                nuisance_reaches_real.append(f"x{lev:.0f} {prof} (median r* {med:.3f})")
        print()
    print("Q1 breaking point (lowest level with near-hit < 0.90): "
          + ", ".join(f"{p}: {'x%.0f' % breaks[p] if p in breaks else 'none up to x6'}" for p in PROFILE_NAMES))
    print("Q2 sigma: " + ("HONEST (cover2s >= 0.90 in every cell)" if not overconf else "OVERCONFIDENT in " + ", ".join(overconf)))
    print("Q3 nuisances vs real-data r*: " + ("RULED OUT (median r* > %.2f in every cell up to x6)" % REAL_RSTAR_MAX
                                              if not nuisance_reaches_real else "NOT RULED OUT: " + "; ".join(nuisance_reaches_real)))


if __name__ == "__main__":
    main()
