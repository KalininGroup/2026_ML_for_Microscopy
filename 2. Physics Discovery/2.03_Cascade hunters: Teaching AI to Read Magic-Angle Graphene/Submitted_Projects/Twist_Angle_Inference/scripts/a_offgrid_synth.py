"""Synthetic off-grid test: leave the edge out of C's library. Lab log entries 32-33.

    PYTHONPATH=src python scripts/a_offgrid_synth.py [--per-cell 4]

Fresh pseudo-experiments from the organisers' forward model at theta = 1.10 (top) and 1.00 (bottom);
C's matcher (read-only, origin/c/inference d6e6046) is built with a reduced library so the truth sits
Delta beyond the library edge. Libraries are reduced by filtering theory_index inside this process
only; no file in C's tree changes. Protocol and verdict rules fixed in entry 32.
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid
import ch_team.inference as ci                                   # C's module

LEVEL_NAMES = ("easy", "medium", "hard")
PROFILE_NAMES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
FULL_INDEX = ci.theory_index()
ARMS = {"top": (1.10, 9901, [(0.02, lambda t: t <= 1.08 + 1e-9), (0.04, lambda t: t <= 1.06 + 1e-9), (0.08, lambda t: t <= 1.02 + 1e-9)]),
        "bottom": (1.00, 9951, [(0.02, lambda t: t >= 1.02 - 1e-9), (0.04, lambda t: t >= 1.04 - 1e-9), (0.08, lambda t: t >= 1.08 - 1e-9)])}


def draw(names, per_cell, seed):
    """As ch_team.simulate.draw (grid wong2020-low, max_nu_gap 0.151, jitter 0.7-1.3), every (level, profile) cell."""
    grid, out = Grid.like("wong2020-low"), []
    for li, lev in enumerate(LEVEL_NAMES):
        for pi, prof in enumerate(PROFILE_NAMES):
            rng = np.random.default_rng(seed + 101 * li + 17 * pi)
            for _ in range(per_cell):
                name = names[rng.integers(len(names))]
                p = params_for(PROFILES[prof], LEVELS[lev], rng, jitter=(0.7, 1.3))
                pe = make_pseudo(ch.load_theory(name), p, grid, rng, max_nu_gap=0.151, noise=True)
                out.append(({k: pe[k] for k in ("bias", "gate", "didv", "current")}, name, lev, prof))
    return out


def matcher(keep):
    ci.theory_index = lambda: [r for r in FULL_INDEX if keep(float(r["theta"]))]
    try:
        return ci.CascadeMatcher()
    finally:
        ci.theory_index = lambda: list(FULL_INDEX)


def run(M, items):
    out = []
    for pe, *_ in items:
        pr, _, diag = M.infer_diagnostics(pe)
        out.append((pr.theta, diag["r_star"], max(pr.posterior.values())))
    return np.array(out)


def auc(neg, pos):
    """P(score of a control item > score of an off-library item): high = the score flags off-library items."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float(((neg[:, None] > pos[None, :]).mean() + 0.5 * (neg[:, None] == pos[None, :]).mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-cell", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    full = matcher(lambda t: True)
    verdict_edge, flag_r, flag_p = True, True, True
    for side, (theta_true, seed, arms) in ARMS.items():
        names = [r["name"] for r in FULL_INDEX if np.isclose(r["theta"], theta_true)]
        items = draw(names, a.per_cell, seed)
        ctl = run(full, items)
        print(f"\n== {side}: truth theta {theta_true:.2f}, {len(items)} items ({len(names)} cascades); "
              f"control (full library): theta correct {np.mean(np.isclose(ctl[:, 0], theta_true)):.3f}, "
              f"median r* {np.median(ctl[:, 1]):.3f}, median max_p {np.median(ctl[:, 2]):.2f}  [{time.time() - t0:.0f} s]", flush=True)
        for delta, keep in arms:
            M = matcher(keep)
            lib = sorted({float(t) for t in M.thetas})
            edge = lib[-1] if side == "top" else lib[0]
            res = run(M, items)
            ef = float(np.mean(np.isclose(res[:, 0], edge)))
            vals, cnt = np.unique(np.round(res[:, 0], 2), return_counts=True)
            a_r, a_p = auc(ctl[:, 1], res[:, 1]), auc(ctl[:, 2], res[:, 2])
            verdict_edge &= ef >= 0.9
            if delta >= 0.04: flag_r &= a_r >= 0.8; flag_p &= a_p >= 0.8
            print(f"   Delta {delta:.2f}: library theta {lib[0]:.2f}..{lib[-1]:.2f} ({M.n_cas} cascades); edge fraction {ef:.3f}; "
                  f"predicted theta {dict(zip(vals.tolist(), cnt.tolist()))}; median r* {np.median(res[:, 1]):.3f} (AUC {a_r:.2f}), "
                  f"median max_p {np.median(res[:, 2]):.2f} (AUC {a_p:.2f})  [{time.time() - t0:.0f} s]", flush=True)
    print(f"\nVERDICT edge flag: {'RELIABLE' if verdict_edge else 'UNRELIABLE'}; "
          f"r* as off-library flag: {'USABLE' if flag_r else 'NOT USABLE'}; max_p as off-library flag: {'USABLE' if flag_p else 'NOT USABLE'} "
          f"(AUC >= 0.8 in every arm with Delta >= 0.04)")


if __name__ == "__main__":
    main()
