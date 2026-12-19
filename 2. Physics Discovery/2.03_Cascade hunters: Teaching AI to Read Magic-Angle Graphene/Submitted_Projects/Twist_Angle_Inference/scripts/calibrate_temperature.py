"""Calibrate the posterior temperature T for the D-018 tolerance-box rule. HANDOFF §6.4.

    PYTHONPATH=scripts python scripts/calibrate_temperature.py --per-cell 25 --seed 7701 \
        --fit-source 22971a3da4da

`a_inference.predict` turns template correlations into a posterior by softmax at temperature T, then
predicts the lattice cell holding the most posterior mass inside the tolerance box (D-018). T = 0 is
the matcher's argmax, which is the shipped default (D-030). This sweeps T on a self-minted bank.

Pre-registered choice rule (written before the first run): T must keep every (level, profile) cell
at >= -1 net item against T = 0, and must beat T = 0 by >= 2 net items overall. The largest such
gain wins, ties go to the smaller T. If no T qualifies, T stays 0 and the rule ships as the identity.

`--fit-source` reuses fits cached under an earlier code hash. That is legitimate only when the
fitting code (fit_axes, refine_scale, symmetry_residual, edge_scale, normalise) is byte-identical
between that hash and now. For 22971a3da4da -> current it is: the only change is `match_best`'s
margin (D-033), which is applied here at match time, not at fit time.
"""
import argparse, time
import numpy as np
from cascade_hunters.baseline import Baseline

from ch_team import simulate, cache
from ch_team.a_inference import posterior, box_argmax
from ch_team.nuisance import match_best

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}
TEMPS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7701)
    ap.add_argument("--fit-source", default=None, help="reuse fits cached under this code hash")
    a = ap.parse_args()

    B = Baseline()
    t0 = time.time()
    lev, prof, hits = [], [], {T: [] for T in TEMPS}
    for li, l in enumerate(LEVELS):
        for pi, p in enumerate(PROFILES):
            items = simulate.draw(a.per_cell, l, p, seed=a.seed + 101 * li + 17 * pi)
            fits = [cache.load(it.pe, a.fit_source) for it in items] if a.fit_source else None
            if fits is None or any(f is None for f in fits):
                fits = cache.fit_many(items)
            for it, f in zip(items, fits):
                ans = it.answer
                _, scores, _ = match_best(it.pe, f, matcher=B)
                for T in TEMPS:
                    (th, ep, ww), _ = box_argmax(posterior(scores, T))
                    hits[T].append(int(abs(th - ans["theta"]) <= 0.021 and abs(ep - ans["eps"]) <= 1.0001
                                       and abs(ww - ans["w0w1"]) < 1e-6))
                lev.append(l); prof.append(p)
    lev, prof = np.array(lev), np.array(prof)
    H = {T: np.array(h) for T, h in hits.items()}

    def weighted(h):
        return sum(WEIGHTS[l] * h[lev == l].mean() for l in LEVELS) / sum(WEIGHTS.values())

    print(f"n = {len(lev)} ({a.per_cell}/cell), seed {a.seed}, fit source "
          f"{a.fit_source or cache.source_hash()}, runtime {time.time() - t0:.0f} s\n")
    print("T        easy   medium hard   weighted  net-vs-T0  worst cell vs T0")
    ok = []
    for T in TEMPS:
        h = H[T]
        worst = min(((h - H[0.0])[(lev == l) & (prof == p)].sum(), f"{l}/{p}")
                    for l in LEVELS for p in PROFILES)
        net = int((h - H[0.0]).sum())
        print(f"{T:<8} " + " ".join(f"{h[lev == l].mean():.3f}" for l in LEVELS)
              + f"   {weighted(h):.3f}     {net:+4d}      {int(worst[0]):+d} {worst[1]}")
        if T > 0 and worst[0] >= -1 and net >= 2:
            ok.append((net, -T))
    pick = 0.0 if not ok else -max(ok)[1]
    print(f"\npre-registered pick: T = {pick}" + ("" if ok else "  (no T qualifies; identity ships)"))


if __name__ == "__main__":
    main()
