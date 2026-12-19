"""B: paired benchmark of reset-position rules on identical items (log B-5).

    python scripts/b_bench_resets.py --n 10 --seed 7300

Rules compared, on the same items (true axes, so A's axis error is excluded):
  switch    reset between the two columns where the tracked band jumps up (B-4 behaviour)
  midpoint  find_resets: midpoint of new-branch onset and old-branch fade

Metrics:
  sym_err   pseudo-experiments are particle-hole symmetric (D-023), so every reset at +x should
            have a partner at -x. sym_err = mean over resets of |x + nearest other reset's x|... i.e.
            distance from -x to the nearest reset. An accuracy check that needs no ground truth.
  unpaired  fraction of resets with no mirror partner within TOL.
  agree     match (within TOL) with the same rule on the noise-free render of the same cascade.
  resets/item, ms/item.
Paired 95 % bootstrap CI on per-item sym_err, midpoint - switch.
Near-hit and cover2s: not measured (no matcher consumes these yet).
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP
from ch_team.features import band_energy_per_column, find_resets

TOL, JUMP = 0.15, 15.0
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def rule_switch(didv, bias, nu):
    e = band_energy_per_column(didv, bias)
    j = np.where(np.diff(e) > JUMP)[0]
    return (nu[j] + nu[j + 1]) / 2


def rule_midpoint(didv, bias, nu):
    return np.array([r["nu"] for r in find_resets(didv, bias, nu, min_jump=JUMP)])


RULES = {"switch": rule_switch, "midpoint": rule_midpoint}


def sym(x):
    """per-reset distance from -x to the nearest reset."""
    return np.array([np.min(np.abs(x + v)) for v in x]) if len(x) else np.array([])


def agree(found, ref):
    n = len(found) + len(ref)
    if n == 0:
        return 1.0, 0
    hit = sum(np.any(np.abs(ref - f) <= TOL) for f in found) + \
          sum(np.any(np.abs(found - r) <= TOL) for r in ref)
    return hit / n, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7300)
    a = ap.parse_args()

    refs = {}
    def ref(name, r):
        if (name, r) not in refs:
            pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                             np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
            refs[(name, r)] = RULES[r](pe["didv"], pe["bias"], np.asarray(pe["truth"]["nu_true"]))
        return refs[(name, r)]

    acc = {r: dict(sym=[], item_sym=[], n=0, hit=0.0, w=0, t=0.0) for r in RULES}
    print(f"n={a.n} per cell, seed={a.seed} (+10*level+profile), TOL={TOL}, JUMP={JUMP} mV")
    print(f"{'level':7s}{'profile':15s}" + "".join(f"{r + ' sym':>14s}{r + ' agree':>14s}" for r in RULES))
    for li, level in enumerate(LEVELS):
        for pi, profile in enumerate(PROFILES):
            items = draw(a.n, level, profile, seed=a.seed + 10 * li + pi)
            row = f"{level:7s}{profile:15s}"
            for r, fn in RULES.items():
                s_cell, hit, w = [], 0.0, 0
                for it in items:
                    nu = it.axes.nu(it.pe["gate"])
                    t = time.perf_counter()
                    x = fn(it.pe["didv"], it.pe["bias"], nu)
                    acc[r]["t"] += time.perf_counter() - t
                    s = sym(x); s_cell += list(s); acc[r]["n"] += len(x)
                    acc[r]["item_sym"].append(s.mean() if len(s) else 0.0)
                    h, ww = agree(x, ref(it.cascade, r)); hit += h * ww; w += ww
                acc[r]["sym"] += s_cell; acc[r]["hit"] += hit; acc[r]["w"] += w
                row += f"{np.mean(s_cell):14.3f}{hit / w:14.2f}"
            print(row)
    N = a.n * len(LEVELS) * len(PROFILES)
    print(f"\nall {N} items:")
    for r, A in acc.items():
        s = np.array(A["sym"])
        print(f"  {r:8s} sym_err {s.mean():.3f}  unpaired {np.mean(s > TOL):.3f}  "
              f"agree {A['hit'] / A['w']:.3f}  resets/item {A['n'] / N:.2f}  ms/item {1e3 * A['t'] / N:.2f}")
    d = np.array(acc["midpoint"]["item_sym"]) - np.array(acc["switch"]["item_sym"])
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, N, N)].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"  paired per-item sym_err, midpoint - switch: {d.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}], n={N}")


if __name__ == "__main__":
    main()
