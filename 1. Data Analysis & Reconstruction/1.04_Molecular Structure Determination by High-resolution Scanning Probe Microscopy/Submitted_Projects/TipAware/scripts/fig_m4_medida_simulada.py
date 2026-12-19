"""Molecule 4: measured stack and simulation placed with the registration pose, at the same heights (English, slides).

Usage: python scripts/fig_m4_medida_simulada.py
Uses the registration of `p4_aplicacion_sitio.py` (variant R = H, v3, face "down", A = 1.25 Å, all 11 slices) and
`score.apply_pose`. Outputs: results/figures/m4_medida_en.png (measured stack only) and m4_medida_simulada_en.png.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402
from afmstruct.score import apply_pose  # noqa: E402

spec = importlib.util.spec_from_file_location("p4", ROOT / "scripts/p4_aplicacion_sitio.py")
p4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p4)
FACE, AMP, CORTES = "abajo", 1.25, [0, 3, 6, 10]


def panel(ax, img, title=None):
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper"); ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=12)


def main():
    plots.style()
    E = p4.EXP
    rel = E.z_A - E.z_A[0]
    # solo medida
    fig, axs = plt.subplots(1, 4, figsize=(9.5, 2.8))
    for ax, k in zip(axs, CORTES):
        panel(ax, E.df_Hz[k], f"Δz = +{rel[k]:.1f} Å")
    plots.scalebar(axs[0], E.dx_A, 5.0)
    fig.text(0.5, 0.01, "Molecule 4, measured Δf (constant height; tip retracts left → right)", ha="center", fontsize=11, color="#555555")
    fig.savefig(ROOT / "results/figures/m4_medida_en.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    # medida frente a simulada
    _, _, reg = p4.pose((FACE, AMP, slice(None)))
    d = np.load(p4.OUT / "H" / FACE / p4.dfname(AMP))
    sim = apply_pose(d["df"], d["z"], E.z_A, reg, E.df_Hz.shape[1:])
    fig, axs = plt.subplots(2, 4, figsize=(9.5, 5.0))
    for j, k in enumerate(CORTES):
        panel(axs[0, j], E.df_Hz[k], f"Δz = +{rel[k]:.1f} Å")
        panel(axs[1, j], sim[k])
    axs[0, 0].set_ylabel("measured", fontsize=13); axs[1, 0].set_ylabel("simulated\n(proposed structure)", fontsize=13)
    plots.scalebar(axs[0, 0], E.dx_A, 5.0)
    fig.text(0.5, 0.01, f"Same pose for all heights (registration ZNCC {reg.score:.2f}); ppafm, CO tip 0.5 N/m, A = 1.25 Å peak-to-peak",
             ha="center", fontsize=10, color="#555555")
    fig.savefig(ROOT / "results/figures/m4_medida_simulada_en.png", dpi=200, bbox_inches="tight")
    print("escritas m4_medida_en.png, m4_medida_simulada_en.png; ZNCC", round(reg.score, 3))


if __name__ == "__main__":
    main()
