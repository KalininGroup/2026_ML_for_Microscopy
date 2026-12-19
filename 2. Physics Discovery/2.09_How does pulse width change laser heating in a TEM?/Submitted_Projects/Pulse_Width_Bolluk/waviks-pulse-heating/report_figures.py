"""Figures for the 2-page report: centred beam, film over the whole grid.

    python report_figures.py        # about 4 minutes; needs scikit-fem
Writes outputs/rep_fig1_schematic.png, rep_fig2_curves.png, rep_fig3_checks_profile.png, rep_fig4_movies.png,
outputs/rep_curve_bands.csv, outputs/rep_profile_2d.csv, outputs/rep_checks.csv.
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
import hybrid_offset as ho  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Rectangle, FancyArrowPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
COL = {"S1 graphene, 10 ms": "#5a9e4b", "S2 MoSe2, 10 ms": "#1b6ca8", "S2 MoSe2, 300 us": "#d9822b"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 8, "axes.titlelocation": "left"})


def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=9)


# ------------------------------------------------------------------ heating and cooling bands (axisymmetric hybrid)
def curve_bands(n=200, seed=7):
    ci, geo = hy.cryst_inputs(), hy.geometry_factors()
    rng = np.random.default_rng(seed)
    t = np.geomspace(1e-9, 30e-3, 500)
    phi, A_sin = hm.Case().phi, hm.Case().A_sin
    store = {c[0]: [] for c in hy.CASES}
    zero = 0.0
    for i in range(n + 1):
        p = hy.draw(None if i == 0 else rng)
        rows, steps, eta = hy.run_draw(p, ci, geo, "base")
        for (name, sub, t_on), x in zip(hy.CASES, rows[1:]):
            A_s = p["A_MoSe2"] if sub == "MoSe2" else p["A_graphene"]
            A_o = phi * (A_s + p["A_prec"]) + (1 - phi) * (A_sin + A_s + p["A_prec"])
            S = steps[(sub, hy.K_PREC_AM)] * geo[t_on]
            store[name].append(hm.T0 + eta * hy.pulse_curve(S, A_s + p["A_prec"], A_o, hy.P_MW, t_on, t))
            if i == 0:
                zero = max(zero, float(np.abs(hy.pulse_curve(S, A_s + p["A_prec"], A_o, 0.0, t_on, t)).max()))
    out = []
    for name, arr in store.items():
        a = np.array(arr)
        out.append(pd.DataFrame(dict(case=name, t_s=t, nominal=a[0], p05=np.percentile(a[1:], 5, axis=0), p95=np.percentile(a[1:], 95, axis=0))))
    return pd.concat(out, ignore_index=True), zero


# ------------------------------------------------------------------ 2-D fields at the end of each pulse (centred beam)
def fields_2d():
    basis, free = ho.mesh(); p = hy.draw()
    eta, raw = ho.calibrate(basis, free, p)
    K, M, f, wh = ho.assemble(basis, ho.fields(p, True), 0.0)
    Kf, Mf, ff = K[free][:, free], M[free][:, free], f[free]
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1e-9, 10e-3, 170), [300e-6, 10e-3]]))
    T = np.zeros(basis.N); keep = {}
    for t0, t1 in zip(grid[:-1], grid[1:]):
        T[free] = spla.splu((Mf + (t1 - t0) * Kf).tocsc()).solve(Mf @ T[free] + (t1 - t0) * ff)
        for tk in (300e-6, 10e-3):
            if np.isclose(t1, tk):
                keep[tk] = T.copy() * eta * hy.P_MW
    return basis, keep, eta, raw, wh


def line_profile(basis, T, axis="x", L=9e-6, n=721):
    s = np.linspace(-L, L, n)
    pts = np.vstack([s, 0 * s]) if axis == "x" else np.vstack([0 * s, s])
    return s, np.asarray(basis.probes(pts) @ T).ravel()


# ------------------------------------------------------------------ figures
def fig_schematic(path):
    fig = plt.figure(figsize=(7.2, 2.55))
    ax = fig.add_axes([0.085, 0.15, 0.28, 0.74])
    ax.set_facecolor("#c9c9c9")
    for i in range(-3, 4):
        for j in range(-3, 4):
            ax.add_patch(Circle((i * 4.5, j * 4.5), 1.25, color="#1b6ca8" if (i == j == 0) else "#9ecae1", lw=0, zorder=1))
    for s, ls in ((1.0, "--"), (0.5, "-")):
        ax.add_patch(Ellipse((0, 0), 2 * 5.2 * s, 2 * 3.7 * s, fill=False, ls=ls, color="#d62728", lw=1.1, zorder=3))
    ax.plot([-9, 9], [0, 0], color="k", lw=0.6, ls=":", zorder=2)
    ax.text(9.6, -1.4, "profile line", fontsize=6, ha="right", va="top")
    ax.set_xlim(-10, 10); ax.set_ylim(-8, 8); ax.set_yticks([-5, 0, 5]); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("Top view, to scale")
    ax.text(-9.6, -7.4, "every hole covered by MoSe₂ + a-WSeₓ\nred: beam 1/e² (dashed), half-axes (solid)", fontsize=6, va="bottom")
    ax.text(-0.3, 1.045, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
    # cross-section, not to scale
    ax = fig.add_axes([0.42, 0.04, 0.57, 0.86]); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 5.3)
    ax.text(0, 5.25, "Cross-section, not to scale", fontsize=8, va="top")
    ax.text(-0.04, 0.965, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
    ax.add_patch(Rectangle((0, 1.0), 0.9, 1.0, color="#7f7f7f")); ax.add_patch(Rectangle((9.1, 1.0), 0.9, 1.0, color="#7f7f7f"))
    ax.text(0.45, 0.75, "Si frame\n298 K", ha="center", va="top", fontsize=6.5); ax.text(9.55, 0.75, "Si frame\n298 K", ha="center", va="top", fontsize=6.5)
    holes = [(3.2, 4.0), (4.6, 5.4), (6.0, 6.8)]
    x = 0.9
    for a, b in holes + [(9.1, 9.1)]:
        ax.add_patch(Rectangle((x, 1.82), a - x, 0.18, color="#bdbdbd")); x = b
    ax.add_patch(Rectangle((0.9, 2.0), 8.2, 0.12, color="#e6a141"))
    ax.text(1.0, 2.25, "MoSe₂ + a-WSeₓ film on holes\nand web, absorbs 6 % + 5 %", fontsize=6.5)
    ax.text(1.0, 1.55, "holey SiN, 200 nm (absorbs 0.02 %)", fontsize=6.5)
    ax.add_patch(plt.Polygon([[3.4, 4.4], [6.6, 4.4], [5.6, 2.13], [4.4, 2.13]], color="#d62728", alpha=0.12, lw=0))
    ax.text(5.0, 4.5, "785 nm beam, 5.2 × 3.7 µm (1/e²), 4× the hole", ha="center", fontsize=6.5, color="#d62728")
    for x0, x1 in ((4.2, 1.2), (5.8, 8.8)):
        ax.add_patch(FancyArrowPatch((x0, 1.35), (x1, 1.35), arrowstyle="-|>", mutation_scale=8, color="#444444", lw=0.8))
    ax.text(5.0, 1.15, "heat flows in-plane through the web to the frame (0.25 mm)", ha="center", va="top", fontsize=6.5)
    ax.text(6.75, 2.75, "imaged hole:\nprofile set in ~80 ns", ha="center", fontsize=6.5)
    ax.annotate("", xy=(5.15, 2.06), xytext=(6.0, 2.7), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.6))
    ax.text(8.7, 3.55, "coated web:\nwarms over ~10 ms", ha="center", fontsize=6.5)
    ax.annotate("", xy=(8.3, 2.15), xytext=(8.6, 3.4), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.6))
    fig.savefig(path, dpi=300); plt.close(fig)


def fig_curves(bands, draws, path):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    for k, ax in enumerate(axs[:2]):
        for name, g in bands.groupby("case", sort=False):
            tt = g.t_s.values * 1e3
            ax.fill_between(tt, g.p05, g.p95, color=COL[name], alpha=0.18, lw=0)
            ax.plot(tt, g.nominal, color=COL[name], lw=1.3, label=name.split(" ", 1)[1].replace("us", "µs").replace("MoSe2", "MoSe₂"))
        if k == 0:
            ax.set_xlim(0, 30); ax.set_title("9.2 mW, linear time")
        else:
            ax.set_xscale("log"); ax.set_xlim(1e-5, 30); ax.set_title("Same, log time")
        ax.set_xlabel("time from pulse start (ms)")
    axs[0].set_ylabel("hole-average temperature (K)")
    axs[0].legend(loc="upper right", fontsize=6.5, handlelength=1.1, borderaxespad=0.0)
    ax = axs[2]
    for version, c, mk, lab in (("base", "#1b6ca8", "o", "gap = less absorbed power"), ("base_heat_loss", "#8a8f98", "^", "gap = faster heat loss")):
        d = draws[draws.version == version]
        a = d[d.case == "S2 MoSe2, 10 ms"].set_index("draw").T_9p2mW_K; b = d[d.case == "S2 MoSe2, 300 us"].set_index("draw").T_9p2mW_K
        ax.plot(a.loc[1:], b.loc[1:], mk, ms=2.2, color=c, alpha=0.55, mec="none", label=lab)
        ax.plot(a.loc[0], b.loc[0], mk, ms=5, color=c, mec="k", mew=0.7)
    lim = [400, 720]; ax.plot(lim, lim, color="#6B6B6B", lw=0.7, ls="--"); ax.text(490, 500, "equal", fontsize=6.5, color="#6B6B6B", rotation=45, ha="center", va="bottom", rotation_mode="anchor")
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
    ax.set_xlabel("10 ms end (K)"); ax.set_ylabel("300 µs end (K)"); ax.set_title("Same draw, MoSe₂"); ax.set_xticks([400, 500, 600, 700]); ax.set_yticks([400, 500, 600, 700])
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.0, markerscale=1.6)
    for a_, l in zip(axs, "abc"):
        letter(a_, l)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def fig_checks_profile(basis, keep, cw_raw_draws, path):
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[0.9, 0.65, 1.05, 1.15]))
    s10 = pd.read_csv(Path(__file__).resolve().parent / "data" / "figure-s10-cw-mose2-eels.csv")
    P = s10.reported_laser_power_mW.values; E = s10.approx_exciton_A_peak_eV.values * 1e3
    sl, ic = np.polyfit(P, E, 1)
    ax = axs[0]; ax.plot(P, E, "o", ms=3.5, color="k"); xx = np.linspace(0, P.max() * 1.05, 10); ax.plot(xx, sl * xx + ic, color="#d62728", lw=1)
    ax.set_xlabel("CW power (mW)"); ax.set_ylabel("A-exciton peak (meV)"); ax.set_title("Paper's EELS (Fig. S10)")
    ax.text(0.95, 0.92, f"{sl:.1f} meV/mW\n→ 17 K/mW", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    ax = axs[1]
    v = cw_raw_draws
    ax.bar([0, 1], [np.median(v), 17.0], color=["#bdbdbd", "#1b6ca8"], width=0.6)
    ax.errorbar([0], [np.median(v)], yerr=[[np.median(v) - np.percentile(v, 5)], [np.percentile(v, 95) - np.median(v)]], color="k", lw=0.8, capsize=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["η = 1", "η = 0.13"], fontsize=6.5); ax.set_ylabel("bare MoSe₂ CW rise (K/mW)")
    ax.set_title("CW check"); ax.text(1, 17 + 6, "17", ha="center", fontsize=6.5)
    # 2-D map at the end of 300 us
    ax = axs[2]
    m = basis.mesh; T = keep[300e-6] + hm.T0
    sel = np.all(np.abs(m.p[:, m.t]) < 9.5e-6, axis=(0, 1))
    tp = ax.tripcolor(m.p[0] * 1e6, m.p[1] * 1e6, m.t[:, sel].T, T, shading="gouraud", cmap="inferno", vmin=300)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            ax.add_patch(Circle((i * 4.5, j * 4.5), 1.25, fill=False, ec="w", lw=0.5, ls=":"))
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect("equal"); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title("End of 300 µs pulse")
    cb = fig.colorbar(tp, ax=ax, fraction=0.046, pad=0.03); cb.set_label("T (K)", fontsize=6.5, labelpad=1); cb.ax.tick_params(labelsize=6)
    # line profiles
    ax = axs[3]
    for tk, lab, c in ((10e-3, "end of 10 ms", "#1b6ca8"), (300e-6, "end of 300 µs", "#d9822b")):
        s, Tl = line_profile(basis, keep[tk])
        ax.plot(s * 1e6, Tl + hm.T0, color=c, lw=1.2, label=lab)
    for xc in (-4.5, 0, 4.5):
        ax.axvspan(xc - 1.25, xc + 1.25, color="#9ecae1", alpha=0.35, lw=0)
    ax.set_xlim(-9, 9); ax.set_xlabel("x (µm)"); ax.set_ylabel("T (K)")
    ax.set_title("Profile along y = 0"); ax.legend(loc="upper left", fontsize=6.5); ax.set_ylim(340, 640)
    for a_, l in zip(axs, "abcd"):
        letter(a_, l, -0.3 if l == "b" else -0.22)
    fig.tight_layout(w_pad=0.6); fig.savefig(path, dpi=300); plt.close(fig)


def fig_movies(summary, path):
    import run_all, movie_frames
    s = summary[summary.version == "base"]
    rows = []
    for case, lab in (("S1 graphene, 10 ms", "S1 graphene, 10 ms"), ("S2 MoSe2, 10 ms", "S2 MoSe2, 10 ms"), ("S2 MoSe2, 300 us", "S2 MoSe2, 300 µs")):
        r = s[s.case == case].iloc[0]
        rows.append(dict(case=lab, scenarios="plausible", end_avg_K_min=r.T_9p2mW_K_p05, end_avg_K_max=r.T_9p2mW_K_p95))
    sm = pd.DataFrame(rows)
    fig = run_all.fig_movies(sm, movie_frames.analyse())
    for ax in fig.axes:
        for loc in ("left", "center"):
            t = ax.get_title(loc=loc)
            if t.startswith("Movie S1"):
                ax.set_title(t.replace("predicted", "our model"), loc=loc)
    fig.savefig(path, dpi=300); plt.close(fig)


def main():
    draws = pd.read_csv(OUT / "hybrid_draws.csv"); summary = pd.read_csv(OUT / "hybrid_summary.csv")
    fig_schematic(OUT / "rep_fig1_schematic.png")
    bands, zero = curve_bands(); bands.to_csv(OUT / "rep_curve_bands.csv", index=False)
    fig_curves(bands, draws, OUT / "rep_fig2_curves.png")
    import pickle
    cache = Path(__file__).resolve().parent / ".rep_fields.pkl"
    if cache.exists():
        keep, eta2, raw2 = pickle.load(open(cache, "rb")); basis, _ = ho.mesh()
        from skfem import LinearForm, asm
        wh = ho.assemble(basis, ho.fields(hy.draw(), True), 0.0)[3]
    else:
        basis, keep, eta2, raw2, wh = fields_2d(); pickle.dump((keep, eta2, raw2), open(cache, "wb"))
    s, T3 = line_profile(basis, keep[300e-6]); _, T10 = line_profile(basis, keep[10e-3])
    pd.DataFrame(dict(x_um=s * 1e6, T_300us_K=T3 + hm.T0, T_10ms_K=T10 + hm.T0)).to_csv(OUT / "rep_profile_2d.csv", index=False)
    hole = np.abs(s) <= 1.25e-6
    cw = draws[(draws.version == "base") & (draws.case.str.startswith("CW")) & (draws.draw > 0)].unscaled_K_per_mW.values
    fig_checks_profile(basis, keep, cw, OUT / "rep_fig3_checks_profile.png")
    import movie_regions
    movie_regions.figure(OUT / "rep_fig4_movies.png")
    ck = dict(zero_power_max_rise_K=zero, cw_unscaled_nominal=float(summary.iloc[0].unscaled_K_per_mW), eta_nominal=float(summary.iloc[0].eta),
              eta_2d=eta2, cw_unscaled_2d=raw2,
              centre_minus_edge_300us_K=float(T3[np.argmin(abs(s))] - T3[hole][[0, -1]].mean()),
              centre_minus_edge_10ms_K=float(T10[np.argmin(abs(s))] - T10[hole][[0, -1]].mean()),
              hole_avg_300us_2d=float((wh * keep[300e-6]).sum() / wh.sum() + hm.T0), hole_avg_10ms_2d=float((wh * keep[10e-3]).sum() / wh.sum() + hm.T0),
              web_mid_300us_K=float(np.interp(2.25e-6, s, T3) + hm.T0), web_mid_10ms_K=float(np.interp(2.25e-6, s, T10) + hm.T0))
    pd.DataFrame([ck]).to_csv(OUT / "rep_checks.csv", index=False)
    print(pd.Series(ck).round(3).to_string())


if __name__ == "__main__":
    main()
