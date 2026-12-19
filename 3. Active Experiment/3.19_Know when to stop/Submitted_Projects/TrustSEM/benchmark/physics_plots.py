# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Plots of fisica.csv and correlations of the measurements WITHOUT mask with the error (EXPLORATORY)."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

R = list(csv.DictReader(open("benchmark/results/patrones/fisica.csv")))
TXT = {"id", "muestra", "sem", "detector", "ataque", "tipo", "dwell"}
for r in R:
    for k in r:
        if k not in TXT: r[k] = float(r[k])
    r["err"] = abs(r["desfase"])
ESPEC = {"AsCast": "#2a78d6", "Q980_0h_WC": "#1baf7a", "Q980_9h_AC": "#eda100"}
DET = ["BSE", "SE", "InLens"]
rng = np.random.default_rng(0)


def limpiar(ax):
    ax.grid(color="0.92", lw=0.6); ax.set_axisbelow(True)
    for l in ("top", "right"): ax.spines[l].set_visible(False)


fig, ax = plt.subplots(2, 3, figsize=(15, 9.6))
for k, d in enumerate(DET):
    a = ax[0, k]
    for e, c in ESPEC.items():
        g = [r for r in R if r["detector"] == d and r["muestra"] == e]
        a.scatter([r["fondo_oscuro"] for r in g], [r["iou_otsu"] for r in g], s=14, c=c, alpha=0.75, label=e)
    a.set_title(f"{d}: si el fondo se parece al carburo, falla", fontsize=10); a.set_xlim(-2, 102); a.set_ylim(0, 1)
    a.set_xlabel("fondo tan oscuro como el carburo (%)"); limpiar(a)
ax[0, 0].set_ylabel("acierto al separar por gris (IoU)"); ax[0, 0].legend(frameon=False, fontsize=8)

a = ax[1, 0]
for e, c in ESPEC.items():
    g = [r for r in R if r["detector"] == "BSE" and r["muestra"] == e]
    a.scatter([r["rugosidad"] for r in g], [r["surco"] for r in g], s=14, c=c, alpha=0.75)
a.set_xlabel("carburo más liso que el fondo (veces)"); a.set_ylabel("surco negro en el borde")
a.set_title("BSE: dos problemas físicos distintos", fontsize=10); a.axvline(1, color="0.6", ls="--", lw=1); limpiar(a)

a = ax[1, 1]
grupos = [(e, et) for e in ESPEC for et in ("Nital", "Vilella")]
for x, (e, et) in enumerate(grupos):
    y = [r["err"] for r in R if r["detector"] == "BSE" and r["muestra"] == e and r["ataque"] == et]
    a.scatter(x + rng.uniform(-0.22, 0.22, len(y)), y, s=12, c=ESPEC[e], alpha=0.6, marker="o" if et == "Nital" else "^")
    a.hlines(np.median(y), x - 0.3, x + 0.3, color="0.15", lw=2)
a.set_xticks(range(6), [f"{e.replace('Q980_', '')}\n{et}" for e, et in grupos], fontsize=7.5)
a.set_ylabel("error al contar oscuros (pp)"); a.set_title("BSE: el mejor ataque depende de la muestra", fontsize=10); limpiar(a)

a = ax[1, 2]
for e, c in ESPEC.items():
    g = [r for r in R if r["detector"] == "BSE" and r["muestra"] == e]
    a.scatter([r["sm_eta"] for r in g], [r["err"] for r in g], s=14, c=c, alpha=0.75)
a.set_xlabel("qué tan de dos tonos es la imagen (sin máscara)"); a.set_ylabel("error al contar oscuros (pp)")
a.set_title("BSE: ¿se puede saber sin máscara?", fontsize=10); limpiar(a)
fig.suptitle("EXPLORATORIO: 774 imágenes del dataset completo; cada punto es una imagen", fontsize=13)
fig.tight_layout(); fig.savefig("benchmark/results/patrones/fisica.png", dpi=125)

print("Spearman medida SIN máscara vs error, dentro de cada muestra x detector x ataque (media de 18 grupos; signo coherente)")
claves = sorted({(r["muestra"], r["detector"], r["ataque"]) for r in R if r["detector"] in DET})
for m in ("sm_eta", "sm_valle", "sm_rugosidad", "sm_negro", "sm_oscuro"):
    for d in ("BSE", "todos"):
        v = []
        for k in claves:
            if d != "todos" and k[1] != d: continue
            g = [r for r in R if (r["muestra"], r["detector"], r["ataque"]) == k]
            v.append(spearmanr([r[m] for r in g], [r["err"] for r in g]).statistic)
        v = np.array(v)
        print(f"{m:13s} {d:5s} media {v.mean():+.2f} · grupos con ese signo {np.sum(np.sign(v) == np.sign(v.mean()))}/{len(v)}")
for d in DET:
    g = [r for r in R if r["detector"] == d]
    print(d, "mediana error por voltaje", {int(k): round(float(np.median([r["err"] for r in g if r["voltaje"] == k])), 1) for k in (5, 10, 20)},
          "por dwell", {k: round(float(np.median([r["err"] for r in g if r["dwell"] == k])), 1) for k in ("low", "high")})
