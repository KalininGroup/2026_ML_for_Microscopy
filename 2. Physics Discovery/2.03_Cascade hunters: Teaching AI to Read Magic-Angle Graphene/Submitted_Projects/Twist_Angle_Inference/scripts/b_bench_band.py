"""B: paired benchmark of band_energy_per_column methods on identical items.

    python scripts/b_bench_band.py --n 10 --seed 7300

For every (level, profile) cell, draws n items with simulate.draw (true axes, so A's axis error
is excluded) and runs every method on the SAME items. Per method it reports:

  flips/item   one-column spikes: an up-step > JUMP mV immediately undone by a down-step > JUMP
               mV in the next column (or the reverse). A real reset never bounces back, so each
               spike is an error.
  resets/item  up-steps > JUMP mV (what a naive reset detector would report).
  agree        fraction of resets that match (within TOL in nu) the resets the same method finds
               on a noise-free, distortion-free render of the same cascade. Self-consistency
               under noise, not accuracy against ground truth (there is no reset ground truth).
  ms/item      runtime.

Near-hit and cover2s are not measured: these features feed no matcher yet.
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP
from ch_team.features import band_energy_per_column

JUMP, TOL = 15.0, 0.15
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def up_steps(nu, e):
    i = np.where(np.diff(e) > JUMP)[0]
    return (nu[i] + nu[i + 1]) / 2


def flips(e):
    s = np.diff(e)
    return int(np.sum(((s[:-1] > JUMP) & (s[1:] < -JUMP)) | ((s[:-1] < -JUMP) & (s[1:] > JUMP))))


def agree(found, ref):
    if len(found) == 0 and len(ref) == 0:
        return 1.0, 0
    hit = sum(np.any(np.abs(ref - f) <= TOL) for f in found) + \
          sum(np.any(np.abs(found - r) <= TOL) for r in ref)
    return hit / (len(found) + len(ref)), len(found) + len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7300)
    ap.add_argument("--methods", default="argmax,track")
    a = ap.parse_args()
    methods = a.methods.split(",")

    ref_cache = {}
    def reference(name, m):
        if (name, m) not in ref_cache:
            pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                             np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
            nu = np.asarray(pe["truth"]["nu_true"])
            ref_cache[(name, m)] = up_steps(nu, band_energy_per_column(pe["didv"], pe["bias"], method=m))
        return ref_cache[(name, m)]

    tot = {m: dict(flips=0, resets=0, hit=0.0, w=0, t=0.0) for m in methods}
    per_item = {m: [] for m in methods}          # flips per item, same item order for every method
    print(f"n={a.n} per cell, seed={a.seed} (+cell offset), JUMP={JUMP} mV, TOL={TOL}")
    print(f"{'level':7s}{'profile':15s}" + "".join(f"{m + ' flips':>14s}{m + ' agree':>14s}" for m in methods))
    for li, level in enumerate(LEVELS):
        for pi, profile in enumerate(PROFILES):
            items = draw(a.n, level, profile, seed=a.seed + 10 * li + pi)
            row = f"{level:7s}{profile:15s}"
            for m in methods:
                fl, hit, w = 0, 0.0, 0
                for it in items:
                    nu = it.axes.nu(it.pe["gate"])
                    t = time.perf_counter()
                    e = band_energy_per_column(it.pe["didv"], it.pe["bias"], method=m)
                    tot[m]["t"] += time.perf_counter() - t
                    found = up_steps(nu, e)
                    fl += flips(e); tot[m]["resets"] += len(found); per_item[m].append(flips(e))
                    h, ww = agree(found, reference(it.cascade, m)); hit += h * ww; w += ww
                tot[m]["flips"] += fl; tot[m]["hit"] += hit; tot[m]["w"] += w
                row += f"{fl / a.n:14.2f}{(hit / w if w else float('nan')):14.2f}"
            print(row)
    N = a.n * len(LEVELS) * len(PROFILES)
    print(f"\nall {N} items:")
    for m in methods:
        T = tot[m]
        print(f"  {m:7s} flips/item {T['flips'] / N:.2f}  resets/item {T['resets'] / N:.2f}  "
              f"agree {T['hit'] / T['w']:.3f}  ms/item {1e3 * T['t'] / N:.2f}")
    if len(methods) == 2:                        # paired bootstrap over items, 95 % interval
        d = np.array(per_item[methods[1]]) - np.array(per_item[methods[0]])
        rng = np.random.default_rng(0)
        boot = [d[rng.integers(0, N, N)].mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  paired flips/item, {methods[1]} - {methods[0]}: {d.mean():+.2f} "
              f"[95% CI {lo:+.2f}, {hi:+.2f}], n={N}")


if __name__ == "__main__":
    main()
