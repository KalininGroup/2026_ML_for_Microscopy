"""Figure for the ppafm smoke test (phase 0): simulated Δf slices of PTCDA at several heights.

Usage: python fase0_plot_ppafm_test.py <df path without extension> <output png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ppafm import io

src, out = sys.argv[1], sys.argv[2]
df, lvec, _, _ = io.load_scal_field(src, data_format="xsf")  # Hz
# Observado en ppafm 0.4.1: el array sale como (nx, ny, nz) aunque el docstring diga (nz, ny, nx).
df = np.transpose(df, (2, 1, 0))  # -> (nz, ny, nx)
nz = df.shape[0]
z0, lz = lvec[0][2], lvec[3][2]
zs = z0 + np.arange(nz) * lz / (nz - 1)  # posición del punto de anclaje de la punta (Å), ver lvec
idx = np.linspace(nz - 1, 0, 4).astype(int)  # de lejos a cerca
ext = [lvec[0][0], lvec[0][0] + lvec[1][0], lvec[0][1], lvec[0][1] + lvec[2][1]]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, i in zip(axs, idx):
    im = ax.imshow(df[i], origin="lower", cmap="gray", extent=ext)
    ax.set_title(f"z_PP = {zs[i]:.2f} Å (índice {i})")
    ax.set_xlabel("x (Å)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Δf (Hz)")
axs[0].set_ylabel("y (Å)")
fig.suptitle("ppafm 0.4.1, ejemplo oficial PTCDA_single: punta CO, klat=0.5 N/m, Q=-0.10 e, A=2.0 Å, escaneo inclinado\n"
             "scripts/fase0_ppafm_test.sh + scripts/fase0_plot_ppafm_test.py (CPU). z_PP: eje z de la rejilla Δf (lvec); ppafm etiqueta Tip_z = z_PP + 4 Å (r0Probe)", fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=120)
print("guardado", out, "df shape", df.shape, "z rango", zs[0], zs[-1], "Δf rango Hz", df.min(), df.max())
