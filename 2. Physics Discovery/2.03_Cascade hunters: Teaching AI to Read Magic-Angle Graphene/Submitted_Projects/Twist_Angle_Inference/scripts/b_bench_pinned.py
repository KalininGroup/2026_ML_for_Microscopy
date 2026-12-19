"""B: paired benchmark of find_pinned_windows settings on identical items (log B-6).

    python scripts/b_bench_pinned.py --n 40 --seed 7400 --tols 3,5

Same items for every setting (true axes). Per setting:
  sym_c    mirror error of window centres: pseudo-experiments are symmetric (D-023), so a window
           centred at c should have a partner centred at -c. Distance from -c to nearest centre.
  sym_w    width difference to that mirror partner.
  unpaired fraction of windows with no mirror partner within TOL.
  agree    centres matching (within TOL) the same setting on the noise-free render.
  win/item, ms/item.
Paired 95 % bootstrap CI on per-item sym_c, second setting minus first.
Near-hit and cover2s: not measured (no matcher consumes these yet).
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP
from ch_team.features import find_pinned_windows

TOL = 0.15
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def mirror(c, w):
    if not len(c):
        return np.array([]), np.array([])
    k = [np.argmin(np.abs(c + x)) for x in c]
    return np.abs(c + c[k]), np.abs(w - w[k])


def agree(found, ref):
    n = len(found) + len(ref)
    if n == 0:
        return 1.0, 0
    hit = sum(np.any(np.abs(ref - f) <= TOL) for f in found) + \
          sum(np.any(np.abs(found - r) <= TOL) for r in ref)
    return hit / n, n


def run(didv, bias, nu, tol):
    w = find_pinned_windows(didv, bias, nu, tol=tol)
    return np.array([x["center_nu"] for x in w]), np.array([x["width"] for x in w])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7400)
    ap.add_argument("--tols", default="3,5")
    a = ap.parse_args()
    tols = [float(t) for t in a.tols.split(",")]

    refs = {}
    def ref(name, t):
        if (name, t) not in refs:
            pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                             np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
            refs[(name, t)] = run(pe["didv"], pe["bias"], np.asarray(pe["truth"]["nu_true"]), t)[0]
        return refs[(name, t)]

    acc = {t: dict(sc=[], sw=[], item=[], n=0, hit=0.0, wt=0, t=0.0) for t in tols}
    print(f"n={a.n} per cell, seed={a.seed} (+10*level+profile), TOL={TOL}")
    print(f"{'level':7s}{'profile':15s}" + "".join(f"{'tol' + str(t) + ' sym_c':>13s}{'agree':>7s}" for t in tols))
    for li, level in enumerate(LEVELS):
        for pi, profile in enumerate(PROFILES):
            items = draw(a.n, level, profile, seed=a.seed + 10 * li + pi)
            row = f"{level:7s}{profile:15s}"
            for t in tols:
                sc_cell, hit, wt = [], 0.0, 0
                for it in items:
                    nu = it.axes.nu(it.pe["gate"])
                    t0 = time.perf_counter()
                    c, w = run(it.pe["didv"], it.pe["bias"], nu, t)
                    acc[t]["t"] += time.perf_counter() - t0
                    sc, sw = mirror(c, w)
                    sc_cell += list(sc); acc[t]["sw"] += list(sw); acc[t]["n"] += len(c)
                    acc[t]["item"].append(sc.mean() if len(sc) else 0.0)
                    h, ww = agree(c, ref(it.cascade, t)); hit += h * ww; wt += ww
                acc[t]["sc"] += sc_cell; acc[t]["hit"] += hit; acc[t]["wt"] += wt
                row += f"{np.mean(sc_cell):13.3f}{hit / wt:7.2f}"
            print(row)
    N = a.n * len(LEVELS) * len(PROFILES)
    print(f"\nall {N} items:")
    for t, A in acc.items():
        sc = np.array(A["sc"])
        print(f"  tol {t:g} mV: sym_c {sc.mean():.3f}  sym_w {np.mean(A['sw']):.3f}  "
              f"unpaired {np.mean(sc > TOL):.3f}  agree {A['hit'] / A['wt']:.3f}  "
              f"win/item {A['n'] / N:.2f}  ms/item {1e3 * A['t'] / N:.2f}")
    if len(tols) == 2:
        d = np.array(acc[tols[1]]["item"]) - np.array(acc[tols[0]]["item"])
        rng = np.random.default_rng(0)
        lo, hi = np.percentile([d[rng.integers(0, N, N)].mean() for _ in range(2000)], [2.5, 97.5])
        print(f"  paired per-item sym_c, tol {tols[1]:g} - tol {tols[0]:g}: {d.mean():+.3f} "
              f"[95% CI {lo:+.3f}, {hi:+.3f}], n={N}")


if __name__ == "__main__":
    main()
