"""Presentation figures for module A (lab log entries 17-21). Writes figures/a_*.png (git-ignored).

    PYTHONPATH=src python scripts/a_figures.py [--twist-data ~/ch-data-scout/wong2020]

  a_zero_bias_dips.png    nu = +-4 band-insulator dips in zero-bias conductance, vs paper calibration
  a_tip_gating.png        the nu = -4 gap tilts against bias (tip gating); after deshear it is vertical
  a_lever_arm.png         data-only lever arm vs reference on every panel, incl. the theta^2 test
  a_theta_scaling.png     lever arm vs twist angle: Device A at 1.06 and 1.21 deg against theta^2
  a_vs_c.png              paired A-vs-C on 396 fresh synthetic items (needs runs/ac_9801*.json)

Palette: validated reference slots (blue #257de0 = our method, orange #f47230 = comparison), text in
ink greys, single-hue sequential ramp for maps. Light mode only (static PNG).
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
import cascade_hunters as ch
from ch_team.realaxes import fit_gate_axis, fit_tip_gating, deshear, zero_bias_ratio

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cfe2f8", "#7fb2ee", "#257de0", "#0b3d7a"])
OUT = Path("figures")
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlecolor": INK})


def _save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def _ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _cal(e):
    c = e["panel_meta"]["gate_to_filling"]
    return c.get("V_g_cnp", c.get("V_g_cnp_at_Vb0")), c["V_per_nu"]


def fig_zero_bias():
    panels = [("wong2020", "fig1c_low_res", "Wong et al. 2020, Fig. 1c"), ("oh2021", "fig1c", "Oh et al. 2021, Fig. 1c")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for ax, (ds, p, title) in zip(axes, panels):
        e = ch.load_experiment(ds, p); a = fit_gate_axis(e); v0, dv0 = _cal(e)
        g, r = e["gate"], zero_bias_ratio(e["didv"], e["bias"])
        if g[1] < g[0]:
            g, r = g[::-1], r[::-1]
        _ygrid(ax)
        ax.plot(g, r, color=INK, lw=2)
        ymax = r.max() * 1.18
        for v in (v0 - 4 * dv0, v0 + 4 * dv0):
            ax.axvline(v, color=ORANGE, lw=2, ls=(0, (2, 2)))
        for v in (a.v_minus4, a.v_plus4):
            ax.axvline(v, color=BLUE, lw=2)
        ax.text(a.v_minus4, ymax * 0.97, " ν = −4", color=INK, ha="left", va="top")
        ax.text(a.v_plus4, ymax * 0.97, "ν = +4 ", color=INK, ha="right", va="top")
        ax.set_ylim(0, ymax); ax.set_xlim(g[0], g[-1])
        ax.set_xlabel("Gate voltage V$_g$ (V)"); ax.set_ylabel("Zero-bias conductance\n(relative to ±40 mV mean)")
        err = 100 * (a.dv_per_nu / dv0 - 1)
        ax.set_title(f"{title}\nlever arm from the data {a.dv_per_nu:.2f} ± {a.sigma['dv_per_nu']:.2f} V/ν  ·  "
                     f"paper {dv0:.2f}  ({err:+.1f} %)".replace("-", "−"), loc="left", fontsize=11)
    fig.legend([Line2D([], [], color=BLUE, lw=2), Line2D([], [], color=ORANGE, lw=2, ls=(0, (2, 2)))],
               ["ν = ±4 band-insulator dips found in the data (no theory templates)", "paper's gate calibration"],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    _save(fig, "a_zero_bias_dips.png")


def fig_tip_gating():
    e = ch.load_experiment("wong2020", "fig1c_low_res")
    a = fit_gate_axis(e); t = fit_tip_gating(e, a)
    after = deshear(e, t.kappa); t2 = fit_tip_gating(after)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
    for ax, pe, title, k in ((axes[0], e, "As measured", t.kappa), (axes[1], after, "After removing tip gating", t2.kappa)):
        b, g, D = np.asarray(pe["bias"]), np.asarray(pe["gate"]), np.clip(np.asarray(pe["didv"], float), 0, None)
        if g[1] < g[0]:
            g, D = g[::-1], D[:, ::-1]
        D = gaussian_filter(D / (D[np.abs(b) <= 40].mean(0, keepdims=True) + 1e-12), (1, 1))
        rb, rg = np.abs(b) <= 15, (g > a.v_minus4 - 9) & (g < a.v_minus4 + 9)
        im = ax.pcolormesh(g[rg], b[rb], D[np.ix_(rb, rg)], cmap=SEQ, vmin=0, vmax=np.percentile(D[np.ix_(rb, rg)], 98),
                           shading="nearest", rasterized=True)
        bb = np.linspace(-12, 12, 2)
        c0 = a.v_minus4
        ax.plot(c0 + k * bb, bb, color=ORANGE, lw=2.5)
        ax.text(c0 + k * 12 + 0.5, 12, f"gap centre\n{k:+.3f} V/mV".replace("-", "−"), color=INK, va="top", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Gate voltage V$_g$ (V)")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Bias V$_b$ (mV)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("dI/dV (column-normalised)", color=INK); cb.outline.set_visible(False)
    fig.suptitle("Wong 2020 Fig. 1c, the ν = −4 band-insulator gap: the tip acts as a second gate, so the gap tilts "
                 "with bias.\nNeither the organisers' generator nor a 5-axis template fit contains this shear.",
                 x=0.02, ha="left", fontsize=11, color=INK)
    _save(fig, "a_tip_gating.png")


def fig_lever_arm(twist_data, choi_work=None):
    rows = []
    for ds, p, label in (("wong2020", "fig1c_low_res", "Wong 2020 Fig. 1c"), ("oh2021", "fig1c", "Oh 2021 Fig. 1c"),
                         ("choi2021natphys", "fig4a", "Choi 2021 Fig. 4a"), ("wong2020", "fig3a", "Wong 2020 Fig. 3a  (held out)")):
        e = ch.load_experiment(ds, p); a = fit_gate_axis(e); _, dv0 = _cal(e)
        rows.append((label, 100 * (a.dv_per_nu / dv0 - 1), 100 * a.sigma["dv_per_nu"] / dv0, "paper calibration"))
    if twist_data:
        d = Path(twist_data).expanduser()
        pe = dict(bias=1000 * np.loadtxt(d / "ext_fig_4b_bias"), gate=np.loadtxt(d / "ext_fig_4b_gate"),
                  didv=np.loadtxt(d / "ext_fig_4b_didv"))
        a = fit_gate_axis(pe); pred = 9.48 * (1.21 / 1.06) ** 2
        rows.append(("Wong 2020 Ext. Fig. 4, 1.21°  (held out)", 100 * (a.dv_per_nu / pred - 1),
                     100 * a.sigma["dv_per_nu"] / pred, "θ² prediction"))
    if choi_work:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from real_choi_twist import load_folder
        w = Path(choi_work).expanduser()
        for folder, th, cond in (("Fig4/Fig4g", 1.07, "7 K"), ("Fig4/Fig4h", 1.07, "9.5 K"), ("Fig4/Fig4i", 1.07, "20 K"),
                                 ("Fig2/Fig2f", 1.23, "8 T"), ("Fig2/Fig2g", 1.17, "8 T")):
            a = fit_gate_axis(load_folder(w / folder)); pred = 1.287 * (th / 1.06) ** 2
            rows.append((f"Choi 2021 {folder.split('/')[1][3:]}, {th:.2f}°, {cond}  (held out)",
                         100 * (a.dv_per_nu / pred - 1), 100 * a.sigma["dv_per_nu"] / pred, "θ² prediction"))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.9), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-5, 5, color="#f2f2f2", zorder=0)
    ax.axvline(0, color=INK2, lw=1)
    for yi, (label, err, sig, ref) in zip(y, rows):
        col = BLUE if ref == "paper calibration" else INK
        ax.errorbar(err, yi, xerr=sig, fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, capsize=0,
                    mec="white", mew=2)
        ax.text(err, yi + 0.28, f"{err:+.1f} %".replace("-", "−"), ha="center", color=INK, fontsize=10)
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-14, 18)
    ax.set_xlabel("Lever arm from the data, error vs reference (%)")
    # off-scale comparison for Wong Fig. 1c
    yw = y[0]
    ax.annotate("C's template search +15 %  →", xy=(17.8, yw - 0.32), ha="right", va="center", color=ORANGE, fontsize=10)
    ax.annotate("our synthetic-tuned fit +40 %  →", xy=(17.8, yw - 0.62), ha="right", va="center", color=GREY, fontsize=10)
    ax.text(-13.6, y[-1] - 0.75, "shaded: ±5 % (the pass band)", color=INK2, fontsize=9)
    ax.set_ylim(y[-1] - 0.9, y[0] + 0.6)
    ax.set_title("Template-free lever arm on real STM maps: reproducible to ~2 %, but biased low by 1-10 %\n"
                 "(blue: vs the paper's gate calibration; black: vs the θ² prediction from the authors' twist angle;\n"
                 "not shown: 8 maps the method refused - one-sided scans, no zero-bias contrast, out-of-range edges)",
                 loc="left", fontsize=11)
    _save(fig, "a_lever_arm.png")


def fig_theta_scaling(twist_data):
    if not twist_data:
        print("skip a_theta_scaling.png (no --twist-data)")
        return
    d = Path(twist_data).expanduser()
    pe = dict(bias=1000 * np.loadtxt(d / "ext_fig_4b_bias"), gate=np.loadtxt(d / "ext_fig_4b_gate"),
              didv=np.loadtxt(d / "ext_fig_4b_didv"))
    a121 = fit_gate_axis(pe)
    a106 = fit_gate_axis(ch.load_experiment("wong2020", "fig1c_low_res"))
    th = np.linspace(0.95, 1.30, 100)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    _ygrid(ax)
    ax.plot(th, 9.48 * (th / 1.06) ** 2, color=INK2, lw=2, ls=(0, (4, 3)))
    ax.text(1.255, 9.48 * (1.255 / 1.06) ** 2 - 0.55, "θ² law through the\npaper's 1.06° calibration",
            ha="left", va="top", color=INK2, fontsize=10)
    for t, aa, lab in ((1.06, a106, "1.06° (Fig. 1c)"), (1.21, a121, "1.21° (Ext. Fig. 4, held out)")):
        ax.errorbar(t, aa.dv_per_nu, yerr=aa.sigma["dv_per_nu"], fmt="o", ms=9, color=BLUE, elinewidth=2,
                    capsize=0, mec="white", mew=2)
        ax.text(t + 0.008, aa.dv_per_nu - 0.15, f"{lab}\n{aa.dv_per_nu:.2f} ± {aa.sigma['dv_per_nu']:.2f} V/ν",
                color=INK, fontsize=10, va="top")
    ax.set_xlabel("Twist angle θ (°), from the authors' topography")
    ax.set_ylabel("Lever arm from the data (V per ν)")
    ax.set_title("Wong 2020 Device A, one gate, two twist angles:\nthe lever arm grows as θ², as full filling "
                 "n$_s$ ∝ θ² requires (−3.9 % at 1.21°)".replace("-", "−"), loc="left", fontsize=11)
    _save(fig, "a_theta_scaling.png")


def fig_a_vs_c():
    bank, res = Path("runs/ac_9801.json"), Path("runs/ac_9801_c.json")
    if not (bank.exists() and res.exists()):
        print("skip a_vs_c.png (run scripts/ac_export.py and scripts/ac_run_c.py first)")
        return
    rows = json.load(open(bank))["rows"]; out = json.load(open(res))["results"]
    lev = np.array([r["level"] for r in rows])

    def exact(p, t):
        return abs(p["theta"] - t["theta"]) < 1e-6 and abs(p["eps"] - t["eps"]) < 1e-6 and abs(p["w0w1"] - t["w0w1"]) < 1e-6
    A = np.array([exact(r["a_pred"], r["truth"]) for r in rows]); C = np.array([exact(o["C"], r["truth"]) for o, r in zip(out, rows)])
    levels = ("easy", "medium", "hard")
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    y = np.arange(3)[::-1]
    va = [A[lev == l].mean() for l in levels]; vc = [C[lev == l].mean() for l in levels]
    for yi, a_, c_ in zip(y, va, vc):
        ax.plot([a_, c_], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(va, y, s=110, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.scatter(vc, y, s=110, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
    for yi, a_, c_ in zip(y, va, vc):
        ax.text(a_, yi + 0.22, f"A {a_:.3f}", ha="center", color=INK, fontsize=10)
        ax.text(c_, yi + 0.22, f"C {c_:.3f}", ha="center", color=INK, fontsize=10)
    ax.set_yticks(y, levels); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.90, 1.01); ax.set_ylim(-0.5, 2.6)
    ax.set_xlabel("Exact-hit rate (all three parameters on the generating grid point)")
    ax.legend([Line2D([], [], marker="o", ls="", ms=9, color=BLUE), Line2D([], [], marker="o", ls="", ms=9, color=ORANGE)],
              ["A: symmetry axis fit + stock matcher", "C: joint 5-axis template search"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10)
    ax.set_title("Two independent methods, 396 fresh synthetic items (seed 9801): both score near-hit 1.000\n"
                 "(the challenge metric); C is exact more often. Seeding C with A's axes changes 0 items.",
                 loc="left", fontsize=11)
    _save(fig, "a_vs_c.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twist-data", default=None, help="dir with Wong 2020 ext_fig_4b_* (scripts/real_twist_scaling.py)")
    ap.add_argument("--choi-work", default=None, help="extracted Choi 2021 folders (scripts/real_choi_twist.py)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    fig_zero_bias(); fig_tip_gating(); fig_lever_arm(a.twist_data, a.choi_work); fig_theta_scaling(a.twist_data); fig_a_vs_c()


if __name__ == "__main__":
    main()
