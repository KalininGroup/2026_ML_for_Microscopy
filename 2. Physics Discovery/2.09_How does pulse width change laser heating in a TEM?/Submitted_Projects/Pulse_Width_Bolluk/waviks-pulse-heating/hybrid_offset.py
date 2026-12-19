"""Hybrid model in 2-D: laser centre moved toward the SiN hole edge, and cooling at the hole centre vs the edge.

    python hybrid_offset.py        # a few minutes; writes outputs/offset_*.csv, outputs/fig11_offset_schematic.png,
                                   # outputs/fig12_offset_cooling.png

An off-centre beam breaks the axisymmetry of hybrid.py, so this script solves the same hybrid physics in 2-D
(Model C's approach: linear finite elements in scikit-fem on a graded tensor mesh of the 0.5 mm window, edges at 298 K).
  - Hybrid inputs at their nominal values (hybrid.INPUTS, hybrid.py's precursor layer).
  - Every hole covered; MoSe2 and precursor absorb everywhere, SiN 0.02 % on the web (hybrid picture).
  - Holes drawn one by one within 12 um of the imaged hole (square lattice, 4.5 um pitch); further out the web is
    the same Maxwell effective medium as hybrid.py (2.5 um holes are smaller than the mesh there).
  - Calibration as in hybrid.py: one absorbed-power factor eta so bare suspended MoSe2 with a centred beam rises
    17 K/mW as the hole average. The 2-D geometry needs no correction factor here, it is solved directly.
  - Beam: elliptical Gaussian, 1/e2 semi-axes 5.2 um (x) and 3.7 um (y), centre moved along +x by d.
  - Linear model: one unit step response per beam position; pulses by superposition T = P [S(t) - S(t - t_on)].
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heatmodel as hm  # noqa: E402
import hybrid as hy  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
R, PITCH, L_HALF, R_EXPLICIT = 1.25e-6, 4.5e-6, 250e-6, 12e-6
A_X, B_Y = 5.2e-6, 3.7e-6
P_MW = 9.2
OFFSETS = (0.0, 0.6e-6, 1.25e-6)                    # beam centre at the hole centre, halfway, at the hole edge
PROBES = {"hole centre": (0.0, 0.0), "near edge": (1.1e-6, 0.0), "far edge": (-1.1e-6, 0.0), "SiN rim": (1.45e-6, 0.0)}
T_GRID = np.concatenate([[0.0], np.geomspace(1e-9, 60e-3, 260)])


def mesh():
    from skfem import MeshTri, Basis, ElementTriP1
    r = np.concatenate([np.arange(0, 3.0e-6 + 1e-12, 0.06e-6), np.arange(3.0e-6, 12.0e-6 + 1e-12, 0.25e-6),
                        np.geomspace(12e-6, L_HALF, 34)])
    r = np.unique(np.round(r, 12))                     # merge near-duplicate nodes at the joins (no sliver elements)
    g = np.unique(np.concatenate([-r[::-1], r]))
    b = Basis(MeshTri.init_tensor(g, g), ElementTriP1())
    return b, b.complement_dofs(b.get_dofs())


def in_hole(x, y):
    """Explicit hole lattice near the centre; False elsewhere (effective medium handles it)."""
    xi = x - PITCH * np.round(x / PITCH); yi = y - PITCH * np.round(y / PITCH)
    return (np.hypot(xi, yi) < R) & (np.hypot(x, y) < R_EXPLICIT)


def fields(p, precursor):
    L = hm.LAYERS
    phi = hm.Case().phi; fk, fc = (1 - phi) / (1 + phi), 1 - phi
    k_film = p["k_MoSe2"] * L["MoSe2"]["t"] + (hy.K_PREC_AM * L["aWSex"]["t"] if precursor else 0.0)
    c_film = L["MoSe2"]["rho"] * L["MoSe2"]["c"] * L["MoSe2"]["t"] + (L["aWSex"]["rho"] * L["aWSex"]["c"] * L["aWSex"]["t"] if precursor else 0.0)
    k_sin, c_sin = p["k_SiN"] * 200e-9, hm.SIN["rho"] * hm.SIN["c"] * 200e-9
    A_film = p["A_MoSe2"] + (p["A_prec"] if precursor else 0.0); A_sin = hm.Case().A_sin

    def coef(x, y):
        h = in_hole(x, y); far = np.hypot(x, y) >= R_EXPLICIT
        K = np.where(h, k_film, np.where(far, k_film + fk * k_sin, k_film + k_sin))
        C = np.where(h, c_film, np.where(far, c_film + fc * c_sin, c_film + c_sin))
        A = np.where(h, A_film, np.where(far, A_film + fc * A_sin, A_film + A_sin))
        return K, C, A
    return coef


def assemble(basis, coef, d):
    from skfem import BilinearForm, LinearForm, asm
    from skfem.helpers import dot, grad

    @BilinearForm
    def stiff(u, v, w):
        return coef(*w.x)[0] * dot(grad(u), grad(v))

    @BilinearForm
    def mass(u, v, w):
        return coef(*w.x)[1] * u * v

    @LinearForm
    def load(v, w):
        x, y = w.x
        I = 2 / (np.pi * A_X * B_Y) * np.exp(-2 * (x - d) ** 2 / A_X ** 2 - 2 * y ** 2 / B_Y ** 2)
        return coef(x, y)[2] * I * v * 1e-3           # per mW incident

    @LinearForm
    def hole_ind(v, w):
        x, y = w.x
        return (np.hypot(x, y) < R).astype(float) * v
    return asm(stiff, basis).tocsc(), asm(mass, basis).tocsc(), asm(load, basis), asm(hole_ind, basis)


def probe_weights(basis):
    """Interpolation rows for the probe points."""
    out = {}
    for name, (x, y) in PROBES.items():
        P = basis.probes(np.array([[x], [y]]))
        out[name] = np.asarray(P.todense()).ravel()
    return out


def calibrate(basis, free, p):
    K, M, f, wh = assemble(basis, fields(p, False), 0.0)
    T = np.zeros(basis.N); T[free] = spla.spsolve(K[free][:, free], f[free])
    raw = float((wh * T).sum() / wh.sum())
    return hy.INPUTS["slope"][0] / raw, raw


def step_response(basis, free, p, d, probes):
    K, M, f, wh = assemble(basis, fields(p, True), d)
    Kf, Mf, ff = K[free][:, free], M[free][:, free], f[free]
    T = np.zeros(basis.N); rows = [np.zeros(len(probes) + 1)]
    for t0, t1 in zip(T_GRID[:-1], T_GRID[1:]):
        dt = t1 - t0
        T[free] = spla.splu((Mf + dt * Kf).tocsc()).solve(Mf @ T[free] + dt * ff)
        rows.append(np.r_[(wh * T).sum() / wh.sum(), [w @ T for w in probes.values()]])
    return np.array(rows)                              # K per mW, columns: hole average, probes...


def pulse(S, t_on, t):
    s = lambda tt: np.array([np.interp(tt, T_GRID, S[:, j], left=0.0) for j in range(S.shape[1])]).T
    late = np.where((t > t_on)[:, None], s(np.clip(t - t_on, 0, None)), 0.0)
    return s(t) - late


def cooling_metrics(t_after, dT):
    """dT: rise above 298 K after the pulse, starting at the end-of-pulse value."""
    d0 = dT[0]
    t50 = float(np.interp(0.5, (dT / d0)[::-1], t_after[::-1]))
    t90 = float(np.interp(0.1, (dT / d0)[::-1], t_after[::-1])) if (dT / d0).min() < 0.1 else np.nan
    rate = lambda tt: float((d0 - np.interp(tt, t_after, dT)) / tt)
    return dict(rise_end_K=d0, t50_us=t50 * 1e6, t90_ms=t90 * 1e3, mean_rate_first_1us_K_per_s=rate(1e-6),
                mean_rate_first_100us_K_per_s=rate(100e-6), mean_rate_to_50pct_K_per_s=0.5 * d0 / t50)


def run():
    basis, free = mesh()
    p = hy.draw()
    probes = probe_weights(basis)
    eta, raw = calibrate(basis, free, p)
    print(f"2-D nodes {basis.N}; unscaled CW bare MoSe2 {raw:.1f} K/mW (hole average); eta = {eta:.3f}")
    names = ["hole average"] + list(probes)
    curves, rows = [], []
    for d in OFFSETS:
        S = step_response(basis, free, p, d, probes) * eta
        for t_on, lab in ((10e-3, "10 ms"), (300e-6, "300 us")):
            t_after = np.concatenate([[0.0], np.geomspace(1e-9, 50e-3, 420)])
            Tp = pulse(S, t_on, t_on + t_after) * P_MW        # rise after the pulse end
            Th = pulse(S, t_on, np.geomspace(1e-9, t_on, 200)) * P_MW
            for j, nm in enumerate(names):
                m = cooling_metrics(t_after, Tp[:, j])
                rows.append(dict(offset_um=d * 1e6, pulse=lab, point=nm, T_end_K=hm.T0 + Tp[0, j], **m))
                for tt, v in zip(np.geomspace(1e-9, t_on, 200), Th[:, j]):
                    curves.append(dict(offset_um=d * 1e6, pulse=lab, point=nm, phase="heating", t_s=tt, T_K=hm.T0 + v))
                for tt, v in zip(t_after, Tp[:, j]):
                    curves.append(dict(offset_um=d * 1e6, pulse=lab, point=nm, phase="cooling", t_s=t_on + tt, t_after_s=tt, T_K=hm.T0 + v))
        print(f"offset {d * 1e6:.2f} um done")
    met = pd.DataFrame(rows); cur = pd.DataFrame(curves)
    met.to_csv(OUT / "offset_cooling_metrics.csv", index=False); cur.to_csv(OUT / "offset_curves.csv", index=False)
    pd.DataFrame([dict(eta=eta, unscaled_cw_K_per_mW=raw, nodes=basis.N)]).to_csv(OUT / "offset_calibration.csv", index=False)
    figures(met, cur)
    pd.set_option("display.width", 250)
    print(met.round(3).to_string(index=False))
    return met, cur


def figures(met, cur):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    # schematic: top view to scale
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, d in zip(axs, OFFSETS):
        ax.set_facecolor("#d9d9d9")
        for i in range(-2, 3):
            for j in range(-2, 3):
                ax.add_patch(Circle((i * 4.5, j * 4.5), 1.25, color="#9ecae1" if (i or j) else "#3182bd", lw=0))
        for s, a in ((1.0, 0.5), (0.5, 0.25)):   # 1/e2 and 1/e^0.5 contours
            ax.add_patch(Ellipse((d * 1e6, 0), 2 * 5.2 * s, 2 * 3.7 * s, fill=False, ls="--" if s == 1 else "-", color="#d62728", lw=1))
        ax.plot(d * 1e6, 0, "+", color="#d62728", ms=8, mew=1.5)
        for nm, (x, y) in PROBES.items():
            mk = {"hole centre": "o", "near edge": "s", "far edge": "^", "SiN rim": "D"}[nm]
            ax.plot(x * 1e6, y * 1e6, mk, color="k", ms=4)
        ax.set_xlim(-7, 7); ax.set_ylim(-6, 6); ax.set_aspect("equal"); ax.set_xticks([-5, 0, 5]); ax.set_yticks([-5, 0, 5])
        ax.set_title(f"beam centre at x = {d * 1e6:.2f} µm", fontsize=8, loc="left")
        ax.set_xlabel("x (µm)")
    axs[0].set_ylabel("y (µm)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=m, color="k", ls="none", ms=4, label=n) for n, m in (("hole centre", "o"), ("near edge", "s"), ("far edge", "^"), ("SiN rim", "D"))]
    h += [Line2D([], [], color="#d62728", ls="--", label="beam 1/e²"), Line2D([], [], color="#d62728", marker="+", ls="none", label="beam centre")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig11_offset_schematic.png", dpi=300); plt.close(fig)
    # cooling curves and cooling rates
    cols = {"hole centre": "#1b6ca8", "near edge": "#d9822b", "far edge": "#5a9e4b", "SiN rim": "#6B6B6B"}
    sel = lambda d, lab, nm: cur[np.isclose(cur.offset_um, d) & (cur.pulse == lab) & (cur.point == nm) & (cur.phase == "cooling") & (cur.t_after_s > 0)]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for r, lab in enumerate(("10 ms", "300 us")):
        for c, d in enumerate((0.0, 1.25)):
            ax = axs[r, c]
            for nm in cols:
                g = sel(d, lab, nm)
                ax.plot(g.t_after_s * 1e3, g.T_K, color=cols[nm], lw=1.3, ls="--" if nm == "far edge" else "-", label=nm)
            ax.set_xscale("log"); ax.set_xlim(1e-6, 50)
            ax.set_title(f"{lab.replace('us', 'µs')}, beam {'centred' if d == 0 else 'at hole edge'}", fontsize=8, loc="left")
            if c == 0: ax.set_ylabel("temperature (K)")
            if r == 1: ax.set_xlabel("time after pulse end (ms)")
        ax = axs[r, 2]
        for nm in ("hole centre", "near edge", "far edge"):
            for d, ls in ((0.0, "-"), (1.25, ":")):
                g = sel(d, lab, nm); t = g.t_after_s.values; T = g.T_K.values
                rate = -np.gradient(T, t)
                ok = rate > 0
                ax.plot(t[ok] * 1e3, rate[ok], color=cols[nm], ls=ls, lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-6, 50); ax.set_ylim(1e2, 1e10)
        ax.set_title(f"cooling rate, {lab.replace('us', 'µs')}", fontsize=8, loc="left"); ax.set_ylabel("−dT/dt (K/s)")
        if r == 1: ax.set_xlabel("time after pulse end (ms)")
    axs[0, 0].legend(loc="lower left", fontsize=6.5)
    from matplotlib.lines import Line2D
    axs[0, 2].legend(handles=[Line2D([], [], color="k", ls="-", label="beam centred"), Line2D([], [], color="k", ls=":", label="beam at edge")],
                     loc="upper right", fontsize=6.5)
    for ax, l in zip(axs.ravel(), "abcdef"):
        ax.text(-0.16, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig12_offset_cooling.png", dpi=300); plt.close(fig)


def replot():
    figures(pd.read_csv(OUT / "offset_cooling_metrics.csv"), pd.read_csv(OUT / "offset_curves.csv"))


if __name__ == "__main__":
    run()
