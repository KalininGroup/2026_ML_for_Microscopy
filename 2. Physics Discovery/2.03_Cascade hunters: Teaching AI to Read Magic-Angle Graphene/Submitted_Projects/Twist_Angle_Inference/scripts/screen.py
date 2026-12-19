"""Paired screen across every (level, profile) cell. The promotion gate of D-026/D-027.

    python scripts/screen.py --per-cell 33 --seed 9001          # decide-grade, ~400 items
    python scripts/screen.py --per-cell 10 --seed 9001          # quick screen

Reports near-hit per level and per profile for each arm, the paired difference against the
champion with a 95 % CI, and the competition-weighted score (easy 1 : medium 2 : hard 3).
Also reports 2sigma coverage as '-' until we emit sigmas, rather than omitting it.
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline

from ch_team import simulate, cache
from ch_team.interfaces import AxisFit
from ch_team.nuisance import apply_axes, match_best, baseline_axes, SELECT_MARGIN

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=33)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--margin", type=float, default=SELECT_MARGIN,
                    help="selection margin for the champion arm; the D-032 arm is always margin 0")
    a = ap.parse_args()

    B = Baseline()
    idx = {r["name"]: r for r in ch.theory_index()}

    def hit(name, ans):
        r = idx[name]
        return int(abs(r["theta"] - ans["theta"]) <= 0.021 and abs(r["eps"] - ans["eps"]) <= 1.0001
                   and abs(r["w0w1"] - ans["w0w1"]) < 1e-6)

    t0, cells, n_tot = time.time(), {}, 0
    for li, lev in enumerate(LEVELS):
        for pi, prof in enumerate(PROFILES):
            items = simulate.draw(a.per_cell, lev, prof, seed=a.seed + 101 * li + 17 * pi)
            fits = cache.fit_many(items)
            null, sel0, sel, used = [], [], [], []
            for it, f in zip(items, fits):
                ans = it.answer
                d, g = apply_axes(it.pe, baseline_axes(it.pe), bias_axis=False)
                null.append(hit(max(B.scores(d, g).items(), key=lambda kv: kv[1])[0], ans))
                sel0.append(hit(match_best(it.pe, f, matcher=B, margin=0.0)[0], ans))
                name, _, u = match_best(it.pe, f, matcher=B, margin=a.margin)
                sel.append(hit(name, ans)); used.append(u == "fitted")
            cells[(lev, prof)] = (np.array(null), np.array(sel), np.mean(used), np.array(sel0))
            n_tot += len(items)

    print(f"n = {n_tot} ({a.per_cell}/cell), seed {a.seed}, margin {a.margin}, "
          f"runtime {time.time()-t0:.0f} s\n")
    print(f"{'':16s}" + "".join(f"{l:>22s}" for l in LEVELS))
    print(f"{'profile':16s}" + "".join(f"{'null':>8s}{'selector':>10s}{'fit%':>4s}" for _ in LEVELS))
    for prof in PROFILES:
        row = f"{prof:16s}"
        for lev in LEVELS:
            n, s, u, _ = cells[(lev, prof)]
            row += f"{n.mean():8.2f}{s.mean():10.2f}{100*u:4.0f}"
        print(row)

    print()
    for arm in (0, 3, 1):
        per_level = {l: np.concatenate([cells[(l, p)][arm] for p in PROFILES]) for l in LEVELS}
        w = sum(WEIGHTS.values())
        overall = sum(WEIGHTS[l] * per_level[l].mean() for l in LEVELS) / w
        name = {0: "null (baseline axes)", 3: "selector, margin 0", 1: f"selector, margin {a.margin}"}[arm]
        print(f"{name:22s} " + "  ".join(f"{l} {per_level[l].mean():.3f}" for l in LEVELS)
              + f"   weighted {overall:.3f}   cover2s -")

    allnull = np.concatenate([cells[c][0] for c in cells])
    allsel = np.concatenate([cells[c][1] for c in cells])
    d = allsel - allnull
    print(f"\npaired diff (selector - null): {d.mean():+.3f} +- {1.96*d.std(ddof=1)/np.sqrt(len(d)):.3f}")
    alls0 = np.concatenate([cells[c][3] for c in cells])
    d0 = allsel - alls0
    print(f"paired diff (margin - margin 0): {d0.mean():+.3f} +- {1.96*d0.std(ddof=1)/np.sqrt(len(d0)):.3f}"
          f"   ({int(d0.sum()):+d} items)")
    for arm, label in ((3, "margin 0"), (1, f"margin {a.margin}")):
        worst = min(((cells[c][arm] - cells[c][0]).sum(), c) for c in cells)
        print(f"worst cell vs null, {label:14s}: {worst[1]} ({worst[0]:+d} items)   [D-027 blocks at -2 or worse]")


if __name__ == "__main__":
    main()
