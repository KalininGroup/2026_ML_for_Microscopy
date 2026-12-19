# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""New figures of the report (sober style: greys + rust red): real micrographs and paired error cheap->expensive.
Only reads saved images and results; trains nothing and evaluates nothing."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "benchmark/results"
sys.path[:0] = [str(RAIZ / "benchmark"), str(RAIZ / "repos/michack3-reliable-sem/src")]
import harness  # noqa: E402

NEGRO, GRAFITO, GRIS, CLARO, OXIDO = "#171717", "#333333", "#737373", "#D4D4D4", "#A33D2D"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRAFITO, "axes.labelcolor": GRAFITO, "xtick.color": GRAFITO, "ytick.color": GRAFITO})
ds = harness.Dataset(RAIZ / "repos/michack3-reliable-sem/data/processed")
lee = lambda p: {r["roi"]: dict(r, error_pp=float(r["error_pp"]), fraction=float(r["fraction"]), verdad=float(r["verdad"])) for r in csv.DictReader(open(p))}
baja, alta = lee(RES / "externo_B_baja/filas.csv"), lee(RES / "externo_B_alta/filas.csv")

# ---- Figure A: the same region, three views (BSE low/high alignment checked by Erika: 0-1 px in this region)
roi = "Q980_9h_AC_Detail_Vilella"
reg = next(r for r in ds.regions if r["roi"] == roi)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.75))
paneles = [(ds.image(roi, "bse_low"), f"(a) BSE, cheap view\n{reg['views']['bse_low']['dwell_s'] * 1e6:.1f} µs per pixel"),
           (ds.image(roi, "bse_high"), f"(b) BSE, expensive view\n{reg['views']['bse_high']['dwell_s'] * 1e6:.0f} µs per pixel"),
           (None, "(c) reference mask (carbide in black)\ntrue fraction %.1f %%" % (100 * baja[roi]["verdad"]))]
for a, (img, titulo) in zip(ax, paneles):
    if img is None:
        a.imshow(~np.asarray(ds.label(roi)).astype(bool), cmap="gray", vmin=0, vmax=1)
    else:
        a.imshow(img, cmap="gray")
    a.set_title(titulo, fontsize=8, loc="left", color=NEGRO); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color(CLARO)
fig.tight_layout(w_pad=0.6)
fig.savefig(RAIZ / "submission/figA_micrographs.png", dpi=230, bbox_inches="tight")
print("A:", roi, "error barata", round(baja[roi]["error_pp"], 1), "cara", round(alta[roi]["error_pp"], 1))

# ---- Figure C: (a) paired error of the 12 regions; (b) predicted versus truth (held-out evaluation, cheap view)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
a = ax[0]
orden = sorted(baja, key=lambda k: alta[k]["error_pp"] - baja[k]["error_pp"])
for y, k in enumerate(orden):
    b, c = baja[k]["error_pp"], alta[k]["error_pp"]
    peor = c > b
    a.plot([b, c], [y, y], color=OXIDO if peor else GRIS, lw=1.6, solid_capstyle="round")
    a.scatter([b], [y], s=26, color="white", edgecolor=NEGRO, linewidth=1.1, zorder=3)
    a.scatter([c], [y], s=26, color=NEGRO, zorder=3)
a.set_yticks(range(12)); a.set_yticklabels([k.replace("_", " ").replace("Q980 ", "").replace(" WC", "").replace(" AC", "") for k in orden], fontsize=7.2)
a.axvline(5, color=CLARO, lw=1, ls=":"); a.set_ylim(-1.2, 11.6); a.text(5.3, -0.95, "5 pp tolerance", fontsize=7, color=GRIS)
a.set_xlabel("held-out error of the fraction (pp)"); a.set_title("(a) Does the expensive view help each region?", loc="left", fontsize=8.5, color=NEGRO)
a.scatter([], [], s=26, color="white", edgecolor=NEGRO, label="cheap view"); a.scatter([], [], s=26, color=NEGRO, label="expensive view (25x cost)")
a.plot([], [], color=GRIS, lw=1.6, label="improves (6)"); a.plot([], [], color=OXIDO, lw=1.6, label="worsens (6)")
a.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.93)); a.grid(axis="x", color="#EEEEEE", lw=0.6); a.set_axisbelow(True)
b = ax[1]
marcas = {"AsCast": ("o", NEGRO), "Q980_0h_WC": ("s", OXIDO), "Q980_9h_AC": ("^", GRIS)}
b.plot([10, 70], [10, 70], color=CLARO, lw=1, ls="--")
for e, (m, c) in marcas.items():
    g = [r for r in baja.values() if r["specimen"] == e]
    b.scatter([100 * r["verdad"] for r in g], [100 * r["fraction"] for r in g], marker=m, s=34, color=c, edgecolor="white", linewidth=0.7, label=e.replace("Q980_", "Q980 ").replace("_", " "))
b.set_xlim(10, 70); b.set_ylim(10, 70); b.set_aspect("equal"); b.set_xlabel("true carbide fraction (%)"); b.set_ylabel("predicted (%)")
b.set_title("(b) Prediction vs truth (held-out)", loc="left", fontsize=8.5, color=NEGRO); b.legend(frameon=False, fontsize=7, loc="upper left")
b.grid(color="#EEEEEE", lw=0.6); b.set_axisbelow(True)
fig.tight_layout(w_pad=1.5)
fig.savefig(RAIZ / "submission/figC_paired_prediction.png", dpi=230, bbox_inches="tight")
print("C: mejoran", sum(alta[k]["error_pp"] < baja[k]["error_pp"] for k in baja), "empeoran", sum(alta[k]["error_pp"] > baja[k]["error_pp"] for k in baja))
