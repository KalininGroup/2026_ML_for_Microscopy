# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Predicted vs true figure (EN and ES). Only reads already saved CSVs: trains nothing and evaluates nothing."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "benchmark" / "results"
ESPEC = {"AsCast": ("#2a78d6", "o"), "Q980_0h_WC": ("#1baf7a", "s"), "Q980_9h_AC": ("#eda100", "^")}
PANELES = [RES / "externo_B_baja" / "filas.csv", RES / "figura" / "interno_base.csv", RES / "figura" / "interno_union.csv"]
# (MAE of the "training mean" constant in each protocol)
CONSTANTE = [14.26, 15.36, 15.36]
TEXTOS = {
    "en": {"salida": "pred_vs_true.png",
           "titulos": ["A. Delivered method, held-out\n(train 2 specimens, test 1)",
                       "B. Delivered method, internal\n(train 1 specimen, test 2)",
                       "C. + non-rank features, internal\n(not delivered)"],
           "x": "true carbide fraction (%)", "y": "predicted (%)", "ideal": "perfect prediction",
           "error": "error {:.1f} pp (training mean: {:.1f})",
           "suptitle": "Predictions follow the training specimens more than the individual region"},
    "es": {"salida": "pred_vs_real.png",
           "titulos": ["A. Método entregado, prueba apartada\n(entrena 2 muestras, prueba 1)",
                       "B. Método entregado, interno\n(entrena 1 muestra, prueba 2)",
                       "C. + rasgos sin rango, interno\n(no se entrega)"],
           "x": "fracción real de carburo (%)", "y": "predicha (%)", "ideal": "predicción perfecta",
           "error": "error {:.1f} pp (media de entrenamiento: {:.1f})",
           "suptitle": "La predicción sigue más a las muestras de entrenamiento que a cada región"},
}

datos = []
for p in PANELES:
    filas = list(csv.DictReader(p.open()))
    datos.append([(f["specimen"], 100 * float(f["verdad"]), 100 * float(f["fraction"])) for f in filas])

for t in TEXTOS.values():
    fig, ejes = plt.subplots(1, 3, figsize=(12.6, 5.4), sharex=True, sharey=True)
    for ax, d, titulo, const in zip(ejes, datos, t["titulos"], CONSTANTE):
        ax.plot([10, 70], [10, 70], color="0.55", lw=1, ls="--", label=t["ideal"])
        for e, (color, forma) in ESPEC.items():
            pts = [(v, p) for s, v, p in d if s == e]
            ax.scatter(*zip(*pts), s=46, c=color, marker=forma, edgecolors="white", linewidths=1, label=e, zorder=3)
        mae = np.mean([abs(v - p) for _, v, p in d])
        ax.set_title(titulo, fontsize=10)
        ax.text(0.03, 0.97, t["error"].format(mae, const), transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_xlim(10, 70); ax.set_ylim(10, 70); ax.set_aspect("equal")
        ax.set_xlabel(t["x"]); ax.grid(color="0.9", lw=0.6); ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    ejes[0].set_ylabel(t["y"])
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(t["suptitle"], fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    (RAIZ / "submission").mkdir(exist_ok=True)
    fig.savefig(RAIZ / "submission" / t["salida"], dpi=160)
    plt.close(fig)

# numbers quoted in the summary
for nombre, d in zip("ABC", datos):
    grupos, g = [], []
    for fila in d:                     # consecutive groups of 4 regions of one specimen
        g.append(fila)
        if len(g) == 4:
            grupos.append(g); g = []
    disp = np.mean([np.std([p for *_, p in g]) / np.std([v for _, v, _ in g]) for g in grupos])
    corr = np.mean([np.corrcoef([v for _, v, _ in g], [p for *_, p in g])[0, 1] for g in grupos])
    mae_e = {e: round(float(np.mean([abs(v - p) for s, v, p in d if s == e])), 2) for e in ESPEC}
    print(nombre, len(d), "disp", round(float(disp), 2), "corr", round(float(corr), 2), mae_e)
