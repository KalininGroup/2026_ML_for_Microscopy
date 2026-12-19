"""Slide figure: the image follows the DFT density, not the element.

Usage: python scripts/fig_descriptores_atomo.py
Inputs: results/tables/p13_clases_simetria.csv (means per symmetry class) and p13_separacion_elemento.csv
(from scripts/p13_descriptores_atomo.py). Output: results/figures/p13_descriptores_en.png.
Left: Δf in the central slice against the ωB97X-D4/def2-TZVP density 3 Å above the atom, both standardised within
each molecule, one marker per class of symmetry-equivalent atoms (n = 18).
Right: AUC of heteroatom against carbon, training on one molecule and testing on the other; bars = 95 % CI by
bootstrap over atoms (optimistic: atoms of one class are not independent).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

plots.slide_style()
c = pd.read_csv(ROOT / "results/tables/p13_clases_simetria.csv")
a = pd.read_csv(ROOT / "results/tables/p13_separacion_elemento.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
col = {"H2Pc": plots.S_BLUE, "TOAT": plots.S_ORANGE}
mk = {"C": "o", "N": "s", "O": "^"}
for (m, e), g in c.groupby(["molecula", "elem"]):
    ax1.scatter(g.rhoz, g.dfz, s=18 + 8 * g.n, color=col[m], marker=mk[e], edgecolor="white", linewidth=0.8,
                label=f"{m}, {e}", zorder=3)
rho, p = spearmanr(c.rhoz, c.dfz)
ax1.set_xlabel("DFT electron density 3 Å above the atom (z-score)")
ax1.set_ylabel("measured Δf at the atom (z-score)")
ax1.set_title(f"Δf follows density (Spearman {rho:.2f}, n = 18)", fontsize=11)
ax1.legend(fontsize=8.5, loc="lower right", ncol=1)
lab = {"df_mid_Hz_z+log_mid_z": "image (Δf, −LoG)", "vecinos_pesados_z": "connectivity\n(heavy neighbours)", "dist_centroide_A_z": "distance to\ncentroid"}
order = ["df_mid_Hz_z+log_mid_z", "vecinos_pesados_z"]
x = 0
for v in order:
    for i, (_, r) in enumerate(a[a.variables == v].iterrows()):
        ax2.bar(x, r.auc, width=0.8, color=col[r.prueba])
        ax2.errorbar(x, r.auc, yerr=[[r.auc - r.auc_ic_inf], [r.auc_ic_sup - r.auc]], fmt="none", ecolor="#333333", capsize=3)
        ax2.text(x, 0.03, f"test:\n{r.prueba}", ha="center", fontsize=7, color="white")
        x += 1
    x += 0.6
ax2.axhline(0.5, color="#333333", lw=0.8, ls="--"); ax2.text(1.8, 0.52, "chance", fontsize=9, color="#555555", ha="center")
ax2.set_xticks([0.5, 3.1], [lab[v] for v in order]); ax2.set_ylim(0, 1.05); ax2.set_ylabel("AUC, heteroatom vs carbon")
ax2.set_title("Heteroatom vs carbon", fontsize=11); ax2.grid(axis="x", visible=False)
fig.text(0.99, -0.03, "data: H2Pc, TOAT (BNL Box) · ωB97X-D4/def2-TZVP", ha="right", fontsize=6, color="#777777")
fig.tight_layout()
fig.savefig(ROOT / "results/figures/p13_descriptores_en.png", dpi=200)
print("escrita p13_descriptores_en.png")
