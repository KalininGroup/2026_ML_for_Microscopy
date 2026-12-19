"""Paired before/after for a change to the fitting code: identical items, two cached fit sources.

    PYTHONPATH=scripts python scripts/paired_fit_compare.py --seed 9501 --per-cell 33 \
        --before 78d1f16d4c40 --after b1451c91ac4f

Both fit sources must already be cached for these items (run screen.py under each code version).
Reports axis accuracy against the generator's truth (nu_rms, nu_max, |d v_cnp|) per profile for both,
the paired difference, and how many items moved by more than a gate-irrelevant amount. Telemetry
only: nu_rms is blind to the energy axis (D-024), so the score comparison comes from screen.py.
"""
import argparse
import numpy as np

from ch_team import simulate, cache
from ch_team.nuisance import axis_error

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=9501)
    ap.add_argument("--per-cell", type=int, default=33)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    a = ap.parse_args()

    rows = []
    for li, l in enumerate(LEVELS):
        for pi, p in enumerate(PROFILES):
            for it in simulate.draw(a.per_cell, l, p, seed=a.seed + 101 * li + 17 * pi):
                fb, fa = cache.load(it.pe, a.before), cache.load(it.pe, a.after)
                if fb is None or fa is None:
                    raise SystemExit(f"missing fit for an item under {'before' if fb is None else 'after'}")
                eb, ea = axis_error(fb, it), axis_error(fa, it)
                rows.append((p, eb["nu_rms"], ea["nu_rms"], eb["nu_max"], ea["nu_max"],
                             abs(eb["d_v_cnp"]), abs(ea["d_v_cnp"]), abs(fa.v_cnp - fb.v_cnp)))
    prof = np.array([r[0] for r in rows])
    R = np.array([r[1:] for r in rows], float)
    print(f"n = {len(rows)}, seed {a.seed}, before {a.before}, after {a.after}\n")
    print(f"{'profile':14s} {'nu_rms b/a (median)':>22s} {'nu_max b/a':>16s} {'|dVcnp| b/a':>16s} "
          f"{'paired d nu_rms':>18s}")
    for p in PROFILES + ("ALL",):
        m = np.ones(len(rows), bool) if p == "ALL" else prof == p
        d = R[m, 1] - R[m, 0]
        print(f"{p:14s} {np.median(R[m,0]):10.4f} / {np.median(R[m,1]):.4f} "
              f"{np.median(R[m,2]):7.4f} / {np.median(R[m,3]):.4f} "
              f"{np.median(R[m,4]):7.4f} / {np.median(R[m,5]):.4f} "
              f"{d.mean():+10.5f} +- {1.96*d.std(ddof=1)/np.sqrt(m.sum()):.5f}")
    dv = R[:, 6]
    print(f"\n|v_cnp after - before|: median {np.median(dv):.2e} V, p99 {np.percentile(dv,99):.2e}, "
          f"max {dv.max():.2e}; items moved > 0.01 V: {(dv > 0.01).sum()}")


if __name__ == "__main__":
    main()
