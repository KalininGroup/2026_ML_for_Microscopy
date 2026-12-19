"""Slide figures (English) for the extensions of 17 Dec.

Usage: python scripts/fig_extensiones.py
Outputs:
- results/figures/fdbm_en.png: (a) validation of the full-density model against LJ on TOAT and H2Pc
  (results/tables/p20_validacion_conocidas.csv, v2); (b) pair separation at the site of molecule 4 with the four models
  (p18_separacion_detalle.csv: LJ with and without electrostatics, v3; p20_fdbm_separacion_detalle.csv: FDBM with and without).
- results/figures/moleculas_en.png: skeleton fit (global ZNCC, A = 1.25 Å, best face) on the four Murchison molecules
  tested (p4_aplicacion_M4_sitio.csv, e1_aplicacion_M1_sitio.csv, e2_aplicacion_M3/M7_sitio.csv).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402

T = ROOT / "results/tables"
plots.slide_style(10)

# --- FDBM ---
v = pd.read_csv(T / "p20_validacion_conocidas.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
lab = {"TOAT": "TOAT", "H2Pc": "H$_2$Pc"}
for k, mol in enumerate(("TOAT", "H2Pc")):
    h = v[v.molecula == mol].groupby("modelo").zncc_local
    for j, (mdl, col) in enumerate((("LJ", plots.S_NEUTRAL), ("FDBM", plots.S_BLUE))):
        m, lo, hi = h.mean()[mdl], h.min()[mdl], h.max()[mdl]
        a1.bar(k + (j - 0.5) * 0.36, m, 0.34, color=col, label=({"LJ": "Lennard-Jones", "FDBM": "full-density (FDBM)"}[mdl] if k == 0 else None))
        a1.errorbar(k + (j - 0.5) * 0.36, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=plots.S_TEXT, capsize=2.5, elinewidth=1)
a1.set_xticks([0, 1], [lab["TOAT"], lab["H2Pc"]]); a1.set_ylim(0, 1.0); a1.grid(axis="x", visible=False)
a1.set_ylabel("ZNCC with the measured stack\n(mean, range over 6 poses)")
a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=9)
a1.set_title("Known molecules", fontsize=11, pad=44)
dl = pd.read_csv(T / "p18_separacion_detalle.csv"); df = pd.read_csv(T / "p20_fdbm_separacion_detalle.csv")
pairs = [("H", "NH2"), ("H", "OH"), ("NH2", "OH")]
plab = {"H": "H", "NH2": "NH$_2$", "OH": "OH"}
models = [("LJ", dl, 0.0, "#d9d9d9"), ("LJ + DFT electrostatics", dl, -0.1, plots.S_NEUTRAL),
          ("FDBM", df, 0.0, "#9cc3ef"), ("FDBM + DFT electrostatics", df, -0.1, plots.S_BLUE)]
x = np.arange(len(pairs))
for j, (name, t, q, col) in enumerate(models):
    med = [t[(t.carga_e == q) & (t.A == A) & (t.B == B)].d.median() for A, B in pairs]
    a2.bar(x + (j - 1.5) * 0.2, med, 0.19, color=col, label=name)
a2.axhline(2, color=plots.S_TEXT2, ls="--", lw=1); a2.text(2.55, 2.0, " separable", color=plots.S_TEXT2, fontsize=9, va="center")
a2.axhline(1, color=plots.S_TEXT2, ls=":", lw=1); a2.text(2.55, 1.0, " not\n separable", color=plots.S_TEXT2, fontsize=9, va="center")
a2.set_xticks(x, [f"{plab[A]}–{plab[B]}" for A, B in pairs]); a2.set_xlim(-0.5, 2.5); a2.set_ylim(0, 2.9)
a2.set_ylabel("separation ÷ tip-stiffness spread"); a2.grid(axis="x", visible=False)
a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
a2.set_title("Molecule 4 site, simulation", fontsize=11, pad=44)
fig.savefig(ROOT / "results/figures/fdbm_en.png", bbox_inches="tight"); plt.close(fig)

# --- moléculas ---
src = {"4 (M4)": ("p4_aplicacion_M4_sitio.csv", True), "2 (M7)": ("e2_aplicacion_M7_sitio.csv", True),
       "13 (M1)": ("e1_aplicacion_M1_sitio.csv", False), "1 (M3)": ("e2_aplicacion_M3_sitio.csv", False)}
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for k, (name, (f, ok)) in enumerate(src.items()):
    a = pd.read_csv(T / f)
    zz = a[(a.pose_con_cortes == "todos") & (a.amplitud_A == 1.25)].zncc_global_local.max()
    ax.bar(k, zz, 0.6, color=plots.S_BLUE if ok else plots.S_NEUTRAL)
    ax.text(k, zz + 0.01, f"{zz:.2f}", ha="center", va="bottom", fontsize=9)
ax.axhline(0.3, color=plots.S_TEXT2, ls="--", lw=1); ax.text(3.62, 0.3, "site not\ninterpretable\nbelow", fontsize=8.5, color=plots.S_TEXT2, va="center")
ax.set_xticks(range(4), [f"molecule {n}" for n in src]); ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, 0.52)
ax.set_ylabel("skeleton fit (ZNCC)"); ax.grid(axis="x", visible=False)
ax.set_title("Does the proposed skeleton fit the image?", fontsize=11)
fig.savefig(ROOT / "results/figures/moleculas_en.png", bbox_inches="tight"); plt.close(fig)
print("escritas fdbm_en.png, moleculas_en.png")
