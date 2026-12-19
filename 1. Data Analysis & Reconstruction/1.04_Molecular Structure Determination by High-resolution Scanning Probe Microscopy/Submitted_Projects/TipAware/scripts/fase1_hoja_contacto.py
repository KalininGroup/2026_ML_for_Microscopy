"""Phase 1: contact sheet to match the M* dataset folders to Figure 10 of the reference article. READ-ONLY on data/raw.

Per molecule: 4 full-window scans (fill > relleno_min, no saturated pixels) spread between the lowest and the median
height, cropped to the freshly measured window. Usage: python scripts/fase1_hoja_contacto.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from afmstruct.io import read_gxsm  # noqa: E402

ROOT = Path(__file__).parents[1]
cfg = yaml.safe_load(open(ROOT / "configs/fase1.yaml"))
b = pd.read_csv(ROOT / cfg["barridos_csv"])
b = b[(b.ventana_completa == True) & (b.win_ancho_A > 15) & (b.win_alto_A > 15)]
mols = sorted(b.molecula.unique(), key=lambda m: (int("".join(c for c in m if c.isdigit())), m))
N = 4
fig, axs = plt.subplots(len(mols), N, figsize=(2.6 * N, 2.7 * len(mols)), squeeze=False)
for ax in axs.ravel(): ax.axis("off")
for i, mol in enumerate(mols):
    s = b[b.molecula == mol].sort_values("z_setpoint_A")
    s = s.iloc[np.unique(np.linspace(0, max(0, (len(s) - 1) // 2), N).round().astype(int))]
    for ax, r in zip(axs[i], s.itertuples()):
        im = read_gxsm(ROOT / cfg["raw_root"] / mol / f"Cu111-Ar5x-{int(r.scan)}-Xp-McBSP-Freq.nc")
        d = im.data[int(r.win_y0_px):int(r.win_y1_px) + 1, int(r.win_x0_px):int(r.win_x1_px) + 1]
        lo, hi = np.percentile(d, cfg["percentiles_contraste"])
        ax.axis("on"); ax.imshow(d, cmap="gray", vmin=lo, vmax=hi); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{mol} #{int(r.scan)} z={r.z_setpoint_A:.2f} Å\n{r.win_ancho_A:.0f}×{r.win_alto_A:.0f} Å, relleno {r.win_relleno:.2f}", fontsize=7, pad=2)
fig.suptitle("Δf, ventana recién medida, ventanas completas, de la altura más baja a la mediana · scripts/fase1_hoja_contacto.py · configs/fase1.yaml", fontsize=7, y=1.0)
fig.tight_layout(pad=0.3)
out = ROOT / cfg["galeria_dir"] / "hoja_contacto_df.png"
fig.savefig(out, dpi=75); print(out)
