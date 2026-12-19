"""Slide figure (English): measured TOAT and H2Pc with the test-site crop marked.
Usage: python scripts/fig_conocidas_sitio.py → results/figures/conocidas_sitio_en.png
Inputs: sims/paquete4/sims/<mol>/experimento_remuestreado.npz (p12) and results/tables/p15_sitio_conocidas_cortes.csv
(crop centre and radius in the primary pose = best global registration of p12)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

plots.style()
c = pd.read_csv(ROOT / "results/tables/p15_sitio_conocidas_cortes.csv")
reg = pd.read_csv(ROOT / "results/tables/p12_registro_conocidas.csv").sort_values("zncc_local", ascending=False)
TXT = {"TOAT": "TOAT on Au(111): one C=O replaced\nby C=S, C=NH, C=CH$_2$, CH$_2$", "H2Pc": "H$_2$Pc on Au(111): one meso N\nreplaced by CH"}
fig, axs = plt.subplots(2, 1, figsize=(3.6, 6.8))
for ax, mol in zip(axs, ["TOAT", "H2Pc"]):
    e = np.load(ROOT / "sims/paquete4/sims" / mol / "experimento_remuestreado.npz")
    df = e["df"][len(e["z"]) // 2]
    b = reg[reg.molecula == mol].iloc[0]
    r = c[(c.molecula == mol) & (c.cara == b.cara) & (c.amplitud_A == b.amplitud_A)].iloc[0]
    lo, hi = np.percentile(df, [1, 99.5])
    ax.imshow(df, cmap="gray", vmin=lo, vmax=hi); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(Rectangle((r.sitio_col - r.radio_px, r.sitio_fila - r.radio_px), 2 * r.radio_px, 2 * r.radio_px, fill=False, ec="#f28e2b", lw=2.2))
    ax.set_title(TXT[mol], fontsize=11)
    plots.scalebar(ax, 0.1368, 5.0)
fig.text(0.5, -0.02, "Measured Δf (middle height);\norange: site compared with variants", ha="center", fontsize=9, color="#555555")
fig.savefig(ROOT / "results/figures/conocidas_sitio_en.png", dpi=200, bbox_inches="tight")
print("escrita conocidas_sitio_en.png")
