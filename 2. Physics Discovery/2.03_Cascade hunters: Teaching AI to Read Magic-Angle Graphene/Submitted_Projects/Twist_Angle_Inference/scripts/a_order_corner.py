"""Strain vs ordering: which QMC reference, fitted with the IPT library, gives the real-data
w0/w1 = 0.7 and eps 9-10? Lab log entries 53-54.

    PYTHONPATH=src python scripts/a_order_corner.py [--per-cell 15] [--seed 9881]

Three CT-QMC references supplied by the organisers (Crippa; theory/qmc, for_ai.pdf):
  #2 THF, 0 % strain, 11.6 K, symmetric              (cascade_plot_2)
  #3 THF, 0.15 % strain + relaxation, 11.6 K, symmetric (cascade_plot_3)
  #5 THF, 0 % strain, 5.8 K, ordered (K-IVC / K-IVC+VP)  (cascade_plot_5; nu -2.55..0, mirrored as its
     README says: nu -> -nu, omega -> -omega, the same rule as cascade_hunters.io.mirrored)
#5 covers |nu| <= 2.55 only, so every arm uses the same narrower gate grid (-20..20 V, 41 points, about
|nu| <= 2.1 at the nominal 9.5 V/nu) and max_nu_gap 0.251; bias grid as wong2020-low. Organisers'
forward model at x1 and x2 for all four profiles, identical instrument draws for the three sources.
Fitted with the submission pipeline's matcher (C's CascadeMatcher defaults) on |V_b| <= 40 mV.
Rules in entry 53.
"""
import argparse, time
from collections import Counter
from pathlib import Path
import numpy as np
from cascade_hunters import data_dir
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, Grid
from cascade_hunters.io import TheoryCascade
from ch_team.inference import CascadeMatcher, NoFitError

LEVELS = (1.0, 2.0)
PROFILE_NAMES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
E_MAX = 40.0


def load_dat(rel_path, name):
    """(occ = nu + 12, w, A) as C's load_qmc_cascade (scripts/c_qmc_strain_j1.py)."""
    arr = np.loadtxt(Path(data_dir()) / rel_path, dtype=float)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    n_nu, n_w = len(np.unique(arr[:, 0])), len(np.unique(arr[:, 1]))
    assert n_nu * n_w == len(arr), rel_path
    A = np.nan_to_num(arr[:, 2].reshape(n_nu, n_w), nan=0.0)
    return TheoryCascade(w=arr[:n_w, 1], nu=arr[::n_w, 0] - 12.0, Af=A, Ac=np.zeros_like(A), meta=dict(name=name))


def load_plot5():
    """cascade_plot_5/A_tot.csv (nu, w, A), nu -2.55..0 (+ one point at +0.04, dropped); mirror per README."""
    arr = np.loadtxt(Path(data_dir()) / "theory/qmc/cascade_plot_5/A_tot.csv", delimiter=",", skiprows=1)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    nu_u, w = np.unique(arr[:, 0]), np.unique(arr[:, 1])
    A = np.nan_to_num(arr[:, 2].reshape(len(nu_u), len(w)), nan=0.0)
    keep = nu_u <= 1e-9
    nu_n, A_n = nu_u[keep], A[keep]
    pos = nu_n < -1e-9                                   # mirror strictly negative fillings: A(w, -nu) = A(-w, nu)
    nu = np.concatenate([nu_n, -nu_n[pos][::-1]])
    Af = np.concatenate([A_n, A_n[pos][::-1, ::-1]])
    return TheoryCascade(w=w, nu=nu, Af=Af, Ac=np.zeros_like(Af), meta=dict(name="ordered"))


SOURCES = (("#2 unstrained 11.6 K", lambda: load_dat("theory/qmc/cascade_plot_2/aw_tot.dat", "unstrained")),
           ("#3 strained+relaxed 11.6 K", lambda: load_dat("theory/qmc/cascade_plot_3/aw_tot.dat", "strained")),
           ("#5 ordered 5.8 K", load_plot5))


def crop(pe):
    rows = np.abs(np.asarray(pe["bias"], float)) <= E_MAX + 1e-9
    return dict(bias=pe["bias"][rows], gate=pe["gate"], didv=pe["didv"][rows], current=pe["current"][rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=15)
    ap.add_argument("--seed", type=int, default=9881)
    a = ap.parse_args()
    t0 = time.time()
    M = CascadeMatcher()
    grid = Grid(Grid.like("wong2020-low").bias, np.linspace(-20.0, 20.0, 41))
    out = {}
    for src, loader in SOURCES:
        cas = loader()
        fits, nofit = [], 0
        for li, lev in enumerate(LEVELS):
            for pi, prof in enumerate(PROFILE_NAMES):
                rng = np.random.default_rng(a.seed + 101 * li + 17 * pi)     # same draws for every source
                for _ in range(a.per_cell):
                    p = params_for(PROFILES[prof], lev, rng, jitter=(0.7, 1.3))
                    pe = make_pseudo(cas, p, grid, rng, max_nu_gap=0.251, noise=True)
                    pe = {k: np.asarray(pe[k]) for k in ("bias", "gate", "didv", "current")}
                    try:
                        pr, _, d = M.infer_diagnostics(crop(pe))
                        fits.append((round(pr.theta, 2), round(pr.eps, 1), round(pr.w0w1, 1), d["r_star"]))
                    except NoFitError:
                        nofit += 1
        n = len(fits)
        fw = sum(np.isclose(f[2], 0.7) for f in fits) / n
        fe = sum(f[1] >= 9 - 1e-9 for f in fits) / n
        fc = sum(1.06 - 1e-9 <= f[0] <= 1.08 + 1e-9 and f[1] >= 9 - 1e-9 and np.isclose(f[2], 0.7) for f in fits) / n
        out[src] = (fw, fe, fc, n)
        top = Counter(f[:3] for f in fits).most_common(3)
        print(f"== {src}: n {n} (no fit {nofit}); w0/w1 = 0.7: {fw:.2f}; eps >= 9: {fe:.2f}; full corner: {fc:.2f}; "
              f"median r* {np.median([f[3] for f in fits]):.3f}; most common "
              + ", ".join(f"{t[0]:.2f}/{t[1]:g}/{t[2]:.1f} x{c}" for t, c in top) + f"  [{time.time() - t0:.0f} s]", flush=True)
    w2, w3, w5 = (out[s][0] for s, _ in SOURCES)
    print(f"\nPrimary (fraction with w0/w1 = 0.7): #2 {w2:.2f}, #3 {w3:.2f}, #5 {w5:.2f}")
    if w3 < 0.5:
        v = "LEAD NOT REPLICATED (strained + relaxed reference gives w0/w1 = 0.7 in < 0.50 of fits)"
    elif w5 >= 0.5:
        v = "LEAD WEAKENED (ordering also gives w0/w1 = 0.7)"
    elif w2 <= 0.15 and w5 <= 0.15:
        v = "LEAD SHARPENED (w0/w1 = 0.7 specific to strain + relaxation among these references)"
    else:
        v = "AMBIGUOUS"
    print(f"VERDICT (entry 53 rules): {v}")
    print("Secondary (fraction with eps >= 9): " + ", ".join(f"{s.split()[0]} {out[s][1]:.2f}" for s, _ in SOURCES))


if __name__ == "__main__":
    main()
