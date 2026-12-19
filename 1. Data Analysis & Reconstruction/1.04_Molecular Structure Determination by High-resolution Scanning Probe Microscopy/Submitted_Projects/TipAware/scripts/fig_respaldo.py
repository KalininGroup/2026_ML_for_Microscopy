"""Backup-slide figures in English (redrawn from the tables, in the slide style).

Usage: python scripts/fig_respaldo.py
Outputs in results/figures/:
- respaldo_recuperacion_en.png: synthetic recovery of the group (p3_recuperacion_v3_resumen.csv; top-1 with 95 % CI).
- respaldo_ptcda_en.png: PTCDA against 23 candidates (p10_validacion_ptcda.csv; best local ZNCC per candidate).
- respaldo_curvas_en.png: Δf(z) curves: measured against simulated profile (p8b_diagnostico_perfil_z.csv) and rms
  against the decoys (p9_senuelos_curvas_resumen.csv).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

T = ROOT / "results/tables"; F = ROOT / "results/figures"
plots.slide_style(11)

# recuperación sintética
r = pd.read_csv(T / "p3_recuperacion_v3_resumen.csv")
lab = {"V0_misma_punta": "same tip\nas the method", "V1_punta_cargada": "charged tip", "V1_punta_blanda": "softer tip",
       "V1_otra_conformacion": "other\nconformation"}
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, row in enumerate(r.itertuples()):
    ax.bar(i, row.top1, 0.6, color=plots.S_BLUE)
    ax.errorbar(i, row.top1, yerr=[[row.top1 - row.top1_ic_inf], [row.top1_ic_sup - row.top1]], fmt="none", ecolor=plots.S_TEXT, capsize=3)
    ax.text(i, row.top1_ic_sup + 0.03, f"{row.top1:.2f}", ha="center", fontsize=10)
ax.axhline(0.1, color=plots.S_TEXT2, ls="--", lw=1); ax.text(3.88, 0.13, "chance (0.1)", ha="right", va="bottom", fontsize=9, color=plots.S_TEXT2)
ax.set_xticks(range(len(r)), [lab[c] for c in r.condicion]); ax.set_ylim(0, 1.15); ax.set_xlim(-0.6, 3.9)
ax.set_ylabel("right group (top-1), 95 % CI"); ax.grid(axis="x", visible=False)
ax.set_title("Synthetic test: 10 groups, 200 cases per condition", fontsize=12)
fig.savefig(F / "respaldo_recuperacion_en.png", bbox_inches="tight"); plt.close(fig)

# PTCDA
EN = {"perileno": "perylene", "control_pireno": "pyrene (control)", "acido_PTC": "PTC acid"}
p = pd.read_csv(T / "p10_validacion_ptcda.csv").groupby("candidato").zncc_local.max().sort_values(ascending=False)
top = p.head(12)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
cols = [plots.S_ORANGE if c == "PTCDA" else plots.S_NEUTRAL for c in top.index]
ax.barh(range(len(top)), top.values, 0.7, color=cols)
ax.set_yticks(range(len(top)), [EN.get(c, c) for c in top.index], fontsize=9); ax.set_xlim(0.3, 0.7); ax.grid(axis="y", visible=False)
ax.set_xlabel("ZNCC with the measured image (best pose)")
rank = int((p > p["PTCDA"]).sum()) + 1
ax.set_title(f"PTCDA on Ag(111): rank {rank} of {len(p)} candidates", fontsize=12)
fig.savefig(F / "respaldo_ptcda_en.png", bbox_inches="tight"); plt.close(fig)

# curvas puntuales
z = pd.read_csv(T / "p8b_diagnostico_perfil_z.csv"); s = pd.read_csv(T / "p9_senuelos_curvas_resumen.csv").sort_values("rms_Hz")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
a1.fill_between(z.z_sobre_el_cercano_A, z.medida_min_Hz, z.medida_max_Hz, color=plots.S_BLUE, alpha=0.15, lw=0)
a1.plot(z.z_sobre_el_cercano_A, z.medida_media_Hz, color=plots.S_BLUE, label="measured (mean, range)")
a1.plot(z.z_sobre_el_cercano_A, z.simulada_media_Hz, color=plots.S_ORANGE, label="simulated")
a1.set_xlabel("height above the closest approach (Å)"); a1.set_ylabel("Δf (Hz)")
a1.legend(loc="upper right"); a1.set_title("Molecule 4: Δf(z) point spectra", fontsize=12)
top = s.head(10)[::-1]
nm = {"mol4_R_H": "article structure", "mol4_sin_COOH": "same, without COOH", "control_pireno": "pyrene (control)"}
cols = [plots.S_BLUE if c == "mol4_R_H" else (plots.S_AQUA if c == "mol4_sin_COOH" else plots.S_NEUTRAL) for c in top.candidato]
a2.barh(range(len(top)), top.rms_Hz, 0.7, color=cols)
a2.set_yticks(range(len(top)), [nm.get(c, c) for c in top.candidato], fontsize=9); a2.grid(axis="y", visible=False)
a2.set_xlim(top.rms_Hz.min() - 0.3, top.rms_Hz.max() + 0.1)
a2.set_xlabel("rms misfit to the spectra (Hz, lower is better)"); a2.set_title("Against 18 decoys", fontsize=12)
fig.savefig(F / "respaldo_curvas_en.png", bbox_inches="tight"); plt.close(fig)
print("escritas respaldo_recuperacion_en.png, respaldo_ptcda_en.png, respaldo_curvas_en.png")
