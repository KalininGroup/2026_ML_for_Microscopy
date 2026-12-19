"""Figures of the classifier trained on simulations (slides, English).

Usage: python scripts/fig_ml.py → results/figures/ml_en.png, results/figures/ml_descriptores_en.png
Inputs (scripts/p21_ml_sitio.py, configs/ml.yaml): results/tables/p21_ml_visto_frente_no_visto.csv,
p21_ml_metricas.csv, p21_ml_qtaim_xtb_frente_dft.csv, p21_ml_descriptores_medibles.csv.
ml_en.png (a) exact group with a seen and an unseen simulator (charged tip D1, other conformers D3), model against ZNCC;
          (b) balanced accuracy per chemical level with an unseen tip or conformer; chance dashed.
ml_descriptores_en.png (c) QTAIM on the xTB wavefunction against ωB97X-D4 (233 BCPs, same geometry);
          (d) Spearman between predicted-from-image and true values for never-seen groups; pre-set threshold 0.7.
Error bars: 95 % CI by resampling groups.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

T = ROOT / "results/tables"
LEV = {"N1": "presence\n(H or not)", "N2": "shape\nclass", "N3": "attached\natom", "N4": "exact\ngroup"}
DOM = {"D1": "charged tip", "D3": "other conformer"}
DESC = [("h_max_A", "max. height above ring", "geometric"), ("n_pesados", "heavy atoms", "geometric"),
        ("alcance_A", "in-plane reach", "geometric"), ("q_R_xtb_e", "group charge (xTB)", "electronic"),
        ("wbo_CR_xtb", "C–R bond order (xTB)", "electronic"), ("rho_bcp_CR_xtb", "ρ at C–R BCP", "electronic"),
        ("lap_bcp_CR_xtb", "∇²ρ at C–R BCP", "electronic")]


def best_zncc(sub):
    a, b = sub.loc["ZNCC_D0"], sub.loc["ZNCC_multidominio"]
    return a if a.exactitud_balanceada >= b.exactitud_balanceada else b


def main():
    plots.slide_style(11)
    v = pd.read_csv(T / "p21_ml_visto_frente_no_visto.csv")
    m = pd.read_csv(T / "p21_ml_metricas.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    # (a) visto frente a no visto, grupo exacto
    x, ticks = 0.0, []
    for D, dn in DOM.items():
        for cond in ("visto", "no visto"):
            sub = v[(v.dominio == D) & (v.condicion == cond) & (v.nivel == "N4")].set_index("metodo")
            z = sub.loc["ZNCC_multidominio"] if cond == "visto" else best_zncc(sub)
            for dx, r, col in ((-0.19, z, plots.S_NEUTRAL), (0.19, sub.loc["ML"], plots.S_BLUE)):
                a1.bar(x + dx, r.exactitud_balanceada, 0.36, color=col)
                a1.errorbar(x + dx, r.exactitud_balanceada, yerr=[[r.exactitud_balanceada - r.exactitud_balanceada_ic_inf],
                                                                   [r.exactitud_balanceada_ic_sup - r.exactitud_balanceada]],
                            fmt="none", ecolor=plots.S_TEXT, capsize=3, lw=1)
                a1.text(x + dx, r.exactitud_balanceada_ic_sup + 0.02, f"{r.exactitud_balanceada:.2f}", ha="center", fontsize=8.5)
            ticks.append((x, "seen" if cond == "visto" else "unseen"))
            x += 1.0
        a1.text(x - 1.5, -0.17, dn, ha="center", va="top", fontsize=10, color=plots.S_TEXT, transform=a1.get_xaxis_transform())
        x += 0.35
    a1.axhline(0.1, color=plots.S_TEXT2, ls="--", lw=1)
    a1.text(x - 0.45, 0.12, "chance", ha="right", fontsize=8.5, color=plots.S_TEXT2)
    a1.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=9)
    a1.set_ylim(0, 1.32); a1.set_yticks(np.arange(0, 1.01, 0.2)); a1.set_ylabel("exact group, balanced accuracy")
    a1.grid(axis="x", visible=False)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=plots.S_NEUTRAL, label="template matching (ZNCC)"),
                       plt.Rectangle((0, 0), 1, 1, color=plots.S_BLUE, label="learned classifier")],
              loc="upper center", fontsize=9, ncol=2, frameon=False)
    a1.set_title("Learning does not beat matching the right simulation", fontsize=12)
    # (b) niveles con dominio no visto
    for li, lv in enumerate(LEV):
        for di, (D, dn) in enumerate(DOM.items()):
            sub = m[(m.nivel == lv) & (m.dominio_prueba == D)].set_index("metodo")
            mk = "o" if D == "D1" else "s"
            x0 = li + (di - 0.5) * 0.36
            for xx, r, col, fill in ((x0 - 0.07, best_zncc(sub), plots.S_NEUTRAL, "white"), (x0 + 0.07, sub.loc["ML"], plots.S_BLUE, plots.S_BLUE)):
                a2.plot([xx, xx], [r.exactitud_balanceada_ic_inf, r.exactitud_balanceada_ic_sup], color=col, lw=1.6, zorder=2)
                a2.plot(xx, r.exactitud_balanceada, mk, ms=8, mfc=fill, mec=col, mew=1.8, zorder=3)
        ch = m[m.nivel == lv].azar_balanceado.iloc[0]
        a2.plot([li - 0.34, li + 0.34], [ch, ch], ls="--", color=plots.S_TEXT2, lw=1)
    a2.set_xticks(range(len(LEV)), list(LEV.values()), fontsize=9.5)
    a2.set_ylim(0, 1.08); a2.set_ylabel("balanced accuracy, unseen tip or conformer")
    a2.grid(axis="x", visible=False)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=plots.S_BLUE, mec=plots.S_BLUE, label="learned classifier"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=plots.S_NEUTRAL, mew=1.8, label="ZNCC"),
         plt.Line2D([], [], marker="o", ls="", color=plots.S_TEXT2, mfc="none", label="charged tip"),
         plt.Line2D([], [], marker="s", ls="", color=plots.S_TEXT2, mfc="none", label="other conformer"),
         plt.Line2D([], [], ls="--", color=plots.S_TEXT2, label="chance")]
    a2.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=5, frameon=False, columnspacing=1.0)
    a2.set_title("How far down the chemical hierarchy?", fontsize=12)
    fig.savefig(ROOT / "results/figures/ml_en.png", bbox_inches="tight")
    plt.close(fig)

    # figura de apoyo: QTAIM xTB frente a DFT y descriptores para grupos no vistos
    q = pd.read_csv(T / "p21_ml_qtaim_xtb_frente_dft.csv")
    d = pd.read_csv(T / "p21_ml_descriptores_medibles.csv")
    fig, (b1, b2, b3) = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax, k, lab in ((b1, "rho", "ρ at bond critical points (a.u.)"), (b2, "lap", "∇²ρ at bond critical points (a.u.)")):
        ax.scatter(q[f"{k}_dft"], q[f"{k}_xtb"], s=12, color=plots.S_BLUE, alpha=0.7, lw=0)
        lo, hi = min(q[f"{k}_dft"].min(), q[f"{k}_xtb"].min()), max(q[f"{k}_dft"].max(), q[f"{k}_xtb"].max())
        ax.plot([lo, hi], [lo, hi], color=plots.S_TEXT2, lw=0.8, ls=":")
        ax.set_xlabel(f"ωB97X-D4/def2-TZVP"); ax.set_ylabel("GFN2-xTB (+ core densities)")
        ax.set_title(f"{lab}\nSpearman {spearmanr(q[f'{k}_dft'], q[f'{k}_xtb'])[0]:.3f}, {len(q)} BCPs", fontsize=10.5)
    ys = np.arange(len(DESC))[::-1]
    for yi, (k, lab, cat) in zip(ys, DESC):
        col = plots.S_BLUE if cat == "geometric" else plots.S_ORANGE
        for D, mk, off in (("D1", "o", 0.13), ("D3", "s", -0.13)):
            r = d[(d.descriptor == k) & (d.dominio_prueba == D)]
            if not r.empty:
                b3.plot(r.spearman.iloc[0], yi + off, mk, ms=7.5, mfc="white", mec=col, mew=1.8)
    b3.axvline(0.7, color=plots.S_TEXT2, ls="--", lw=1)
    b3.text(0.73, -0.35, "measurable\nif ≥ 0.7\n(set in\nadvance)", ha="left", va="bottom", fontsize=8.5, color=plots.S_TEXT2)
    b3.set_yticks(ys, [lab for _, lab, _ in DESC], fontsize=9.5)
    for t, (_, _, cat) in zip(b3.get_yticklabels(), DESC):
        t.set_color(plots.S_BLUE if cat == "geometric" else plots.S_ORANGE)
    b3.set_xlim(-1, 1); b3.set_xlabel("Spearman, image-predicted vs true, unseen group")
    b3.grid(axis="y", visible=False)
    b3.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=plots.S_TEXT2, label="charged tip"),
                       plt.Line2D([], [], marker="s", ls="", mfc="white", mec=plots.S_TEXT2, label="other conformer")],
              loc="upper left", fontsize=8.5)
    b3.set_title("Property of a group never seen in training", fontsize=10.5)
    fig.savefig(ROOT / "results/figures/ml_descriptores_en.png", bbox_inches="tight")
    print("escritas ml_en.png, ml_descriptores_en.png")


if __name__ == "__main__":
    main()
