"""Strain-vs-solver corner test: which reference physics, fitted with the IPT library, lands in the
real-data corner? Lab log entries 51-52.

    PYTHONPATH=src python scripts/a_strain_corner.py [--per-cell 15] [--seed 9851]

Two CT-QMC reference cascades supplied by the organisers (Crippa; theory/qmc, README): cascade_plot_2
(THF, 0 % strain, 11.6 K) and cascade_plot_3 (THF, 0.15 % strain + relaxation, 11.6 K), both at
theta 1.05, eps 6, w0/w1 0.8, nu -4..4. Loaded exactly as C's scripts/c_qmc_strain_j1.py
(load_qmc_cascade, copied below, credited to C). Fresh pseudo-experiments from the organisers'
forward model at the organisers' levels (x1 medium, x2 hard) for all four profiles; grid wong2020-low,
max_nu_gap 0.151, jitter 0.7-1.3. Each map fitted with the submission pipeline's matcher (C's
CascadeMatcher defaults = the 86-cascade IPT library) on |V_b| <= 40 mV (primary, as the real corner,
entry 41) and on the full window (secondary). Rules in entry 51.
"""
import argparse, time
from collections import Counter
from pathlib import Path
import numpy as np
from cascade_hunters import data_dir
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, Grid
from cascade_hunters.io import TheoryCascade
from ch_team.inference import CascadeMatcher, NoFitError

SOURCES = (("unstrained", "theory/qmc/cascade_plot_2/aw_tot.dat"),
           ("strained+relaxed", "theory/qmc/cascade_plot_3/aw_tot.dat"))
LEVELS = (1.0, 2.0)
PROFILE_NAMES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
E_MAX = 40.0
REAL_CORNER = (12, 15)      # entry 41


def load_qmc_cascade(rel_path, name):
    """C's loader (scripts/c_qmc_strain_j1.py), unchanged in substance: (occ = nu + 12, w_meV, A) -> TheoryCascade."""
    arr = np.loadtxt(Path(data_dir()) / rel_path, dtype=float)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    n_nu, n_w = len(np.unique(arr[:, 0])), len(np.unique(arr[:, 1]))
    if n_nu * n_w != len(arr):
        raise ValueError(f"{rel_path}: non-rectangular grid")
    nu, w = arr[::n_w, 0] - 12.0, arr[:n_w, 1]
    A = np.nan_to_num(arr[:, 2].reshape(n_nu, n_w), nan=0.0)
    return TheoryCascade(w=w, nu=nu, Af=A, Ac=np.zeros_like(A), meta=dict(name=name, solver="qmc", T=11.6))


def in_corner(theta, eps, w0w1):
    return 1.06 - 1e-9 <= theta <= 1.08 + 1e-9 and 9 - 1e-9 <= eps <= 10 + 1e-9 and np.isclose(w0w1, 0.7)


def crop(pe):
    rows = np.abs(np.asarray(pe["bias"], float)) <= E_MAX + 1e-9
    return dict(bias=pe["bias"][rows], gate=pe["gate"], didv=pe["didv"][rows], current=pe["current"][rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=15)
    ap.add_argument("--seed", type=int, default=9851)
    a = ap.parse_args()
    t0 = time.time()
    M = CascadeMatcher()
    grid = Grid.like("wong2020-low")
    rates = {}
    for si, (src, path) in enumerate(SOURCES):
        cas = load_qmc_cascade(path, src)
        res = {"40mV": [], "full": []}
        for li, lev in enumerate(LEVELS):
            for pi, prof in enumerate(PROFILE_NAMES):
                # same seeds for both sources: identical instrument draws, only the physics differs
                rng = np.random.default_rng(a.seed + 101 * li + 17 * pi)
                for _ in range(a.per_cell):
                    p = params_for(PROFILES[prof], lev, rng, jitter=(0.7, 1.3))
                    pe = make_pseudo(cas, p, grid, rng, max_nu_gap=0.151, noise=True)
                    pe = {k: np.asarray(pe[k]) for k in ("bias", "gate", "didv", "current")}
                    for key, m in (("40mV", crop(pe)), ("full", pe)):
                        try:
                            pr, _, d = M.infer_diagnostics(m)
                            res[key].append((lev, prof, (round(pr.theta, 2), round(pr.eps, 1), round(pr.w0w1, 1)), d["r_star"]))
                        except NoFitError:
                            res[key].append((lev, prof, None, float("nan")))
        print(f"== {src} (truth theta 1.05, eps 6, w0/w1 0.8)  [{time.time() - t0:.0f} s]")
        for key in ("40mV", "full"):
            rows = res[key]
            fits = [r for r in rows if r[2] is not None]
            k = sum(in_corner(*r[2]) for r in fits)
            rates[(src, key)] = (k, len(fits))
            top = Counter(r[2] for r in fits).most_common(3)
            print(f"  {key:5s}: corner {k}/{len(fits)} = {k / len(fits):.2f}; no fit {len(rows) - len(fits)}; "
                  f"median r* {np.nanmedian([r[3] for r in rows]):.3f}; most common fits "
                  + ", ".join(f"{t[0]:.2f}/{t[1]:g}/{t[2]:.1f} x{c}" for t, c in top))
            if key == "40mV":
                for lev in LEVELS:
                    for prof in PROFILE_NAMES:
                        sel = [r for r in fits if r[0] == lev and r[1] == prof]
                        print(f"      x{lev:.0f} {prof:<13} corner {sum(in_corner(*r[2]) for r in sel)}/{len(sel)}")
    ku, nu_ = rates[("unstrained", "40mV")]
    ks, ns = rates[("strained+relaxed", "40mV")]
    fu, fs = ku / nu_, ks / ns
    print(f"\nPrimary (|V_b| <= 40 mV): unstrained {ku}/{nu_} = {fu:.2f}; strained+relaxed {ks}/{ns} = {fs:.2f}; "
          f"real data {REAL_CORNER[0]}/{REAL_CORNER[1]} = {REAL_CORNER[0] / REAL_CORNER[1]:.2f}")
    if fs >= 0.5 and fu <= 0.15:
        v = "STRAIN/RELAXATION REPRODUCES THE CORNER"
    elif fs >= 0.5 and fu >= 0.5:
        v = "SOLVER DIFFERENCE (both QMC references land in the corner)"
    elif fs <= 0.15 and fu <= 0.15:
        v = "NEITHER (no QMC reference reproduces the corner)"
    else:
        v = "AMBIGUOUS"
    print(f"VERDICT (entry 51 rules): {v}")


if __name__ == "__main__":
    main()
