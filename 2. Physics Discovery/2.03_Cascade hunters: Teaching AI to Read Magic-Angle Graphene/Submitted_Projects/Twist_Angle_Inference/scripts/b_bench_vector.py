"""B: paired benchmark of the Features.vector layout on identical items (log B-8).

    python scripts/b_bench_vector.py --n 40 --seed 7400

Layouts compared on the same detections (true axes):
  slots   features(): each reset / window goes in the slot of its cluster (RESET_CENTRES)
  sorted  naive: resets sorted left to right, padded with NaN to 7; windows sorted, padded to 8

Metric: position agreement with the noise-free render of the same cascade, entry by entry.
An entry agrees if both are NaN, or both finite and within TOL in nu. A layout where one missing
reset shifts every later entry scores badly here. Reported for reset positions and window
centres separately. Also: slot collisions (items dropped by features()), runtime.
Paired 95 % bootstrap CI on per-item reset-position agreement, slots - sorted.
Near-hit and cover2s: not measured (C's matcher does not consume this vector yet).
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP
from ch_team.features import features, RESET_CENTRES

TOL = 0.15
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
NR, NW = len(RESET_CENTRES), len(RESET_CENTRES) + 1


def layouts(f):
    v = f.vector
    slots_r, slots_w = v[0:4 * NR:4], v[4 * NR:4 * NR + 2 * NW:2]
    r = sorted(z["nu"] for z in f.parts["resets"])[:NR]
    w = sorted(z["center_nu"] for z in f.parts["pinned_windows"])[:NW]
    sorted_r = np.r_[r, [np.nan] * (NR - len(r))]
    sorted_w = np.r_[w, [np.nan] * (NW - len(w))]
    return {"slots": (slots_r, slots_w), "sorted": (sorted_r, sorted_w)}


def agree(a, b):
    both_nan = np.isnan(a) & np.isnan(b)
    close = np.isfinite(a) & np.isfinite(b) & (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= TOL)
    return np.mean(both_nan | close)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7400)
    a = ap.parse_args()

    refs = {}
    def ref(name):
        if name not in refs:
            pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                             np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
            refs[name] = layouts(features(pe["didv"], pe["bias"], np.asarray(pe["truth"]["nu_true"])))
        return refs[name]

    acc = {m: dict(r=[], w=[]) for m in ("slots", "sorted")}
    drop_r = drop_w = 0; t_total = 0.0
    print(f"n={a.n} per cell, seed={a.seed} (+10*level+profile), TOL={TOL}")
    print(f"{'level':7s}{'profile':15s}{'slots reset':>13s}{'window':>8s}{'sorted reset':>14s}{'window':>8s}")
    for li, level in enumerate(LEVELS):
        for pi, profile in enumerate(PROFILES):
            cell = {m: dict(r=[], w=[]) for m in acc}
            for it in draw(a.n, level, profile, seed=a.seed + 10 * li + pi):
                t0 = time.perf_counter()
                f = features(it.pe["didv"], it.pe["bias"], it.axes.nu(it.pe["gate"]))
                t_total += time.perf_counter() - t0
                drop_r += f.parts["dropped_resets"]; drop_w += f.parts["dropped_windows"]
                got, want = layouts(f), ref(it.cascade)
                for m in acc:
                    cell[m]["r"].append(agree(got[m][0], want[m][0]))
                    cell[m]["w"].append(agree(got[m][1], want[m][1]))
            row = f"{level:7s}{profile:15s}"
            for m in acc:
                acc[m]["r"] += cell[m]["r"]; acc[m]["w"] += cell[m]["w"]
                row += f"{np.mean(cell[m]['r']):{13 if m == 'slots' else 14}.3f}{np.mean(cell[m]['w']):8.3f}"
            print(row)
    N = a.n * len(LEVELS) * len(PROFILES)
    print(f"\nall {N} items (features() {1e3 * t_total / N:.1f} ms/item):")
    for m, A in acc.items():
        print(f"  {m:7s} reset-position agreement {np.mean(A['r']):.3f}  window-centre agreement {np.mean(A['w']):.3f}")
    print(f"  collisions dropped: {drop_r} resets, {drop_w} windows over {N} items")
    d = np.array(acc["slots"]["r"]) - np.array(acc["sorted"]["r"])
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, N, N)].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"  paired per-item reset agreement, slots - sorted: {d.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}], n={N}")


if __name__ == "__main__":
    main()
