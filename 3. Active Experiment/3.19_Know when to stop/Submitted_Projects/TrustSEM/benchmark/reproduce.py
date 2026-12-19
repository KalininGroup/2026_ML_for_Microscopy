#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Regenerates from scratch the per-region table, the official comparators and the final figure.

Usage (from the root):  python benchmark/reproduce.py
This is not a new evaluation: it repeats the frozen held-out runs (FROZEN-PLAN.md) to reproduce them,
without tuning anything and without writing to intentos.log. Outputs in benchmark/results/reproduccion/.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
STARTER = RAIZ / "repos/michack3-reliable-sem"
SALIDA = AQUI / "results" / "reproduccion"
sys.path[:0] = [str(AQUI), str(AQUI / "candidates")]
os.environ["EXTRA"] = "0"
import claude_code_r2 as b
import harness
import mimo_nosup_v2 as nosup

SALIDA.mkdir(parents=True, exist_ok=True)
ds = harness.Dataset(STARTER / "data/processed")


def correr(clase, vista="bse_low"):
    b.VISTA = vista
    filas, _ = harness.evaluar(clase, ds, interno=False)
    return {f["roi"]: f for f in filas}


baja, alta, gmm = correr(b.Metodo), correr(b.Metodo, "bse_high"), correr(nosup.Metodo)

# Official comparators from the starter (including the quality gate), run by its own code.
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, str(STARTER / "scripts/run_baseline.py"), "--data", str(STARTER / "data/processed"),
                    "--output", tmp, "--method", "otsu", "--abstain"], check=True, stdout=subprocess.DEVNULL)
    oficiales = json.loads((Path(tmp) / "summary.json").read_text())["policies"]

# Per-region table
rois = sorted(baja)
media = {r: np.mean([float(ds.label(x["roi"]).mean()) for x in ds.regions if x["specimen"] != baja[r]["specimen"]]) for r in rois}
tabla = []
for r in rois:
    _, aumento, ataque = r.rsplit("_", 2)
    v = baja[r]["verdad"]
    tabla.append({"especimen": baja[r]["specimen"], "aumento": aumento, "ataque": ataque, "verdad_pct": round(100 * v, 1),
                  "constante_err_pp": round(100 * abs(media[r] - v), 2), "B_baja_pct": round(100 * baja[r]["fraction"], 1),
                  "B_baja_err_pp": round(baja[r]["error_pp"], 2), "B_alta_pct": round(100 * alta[r]["fraction"], 1),
                  "B_alta_err_pp": round(alta[r]["error_pp"], 2), "no_supervisado_err_pp": round(gmm[r]["error_pp"], 2),
                  "riesgo_B": round(baja[r]["risk"], 3), "coste_bajo": int(baja[r]["cost"])})
with (SALIDA / "tabla_regiones.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tabla[0])); w.writeheader(); w.writerows(tabla)

e_b = np.array([baja[r]["error_pp"] for r in rois]); c_b = np.array([baja[r]["cost"] for r in rois])
e_a = np.array([alta[r]["error_pp"] for r in rois]); c_a = np.array([alta[r]["cost"] for r in rois])
# B with random upgrades (20 seeds): cheap-view B and, in k randomly drawn regions, the expensive view as well (low + high are both paid).
curva = []
for k in range(len(rois) + 1):
    es, cs = [], []
    for s in range(20):
        sel = np.random.default_rng(s).permutation(len(rois))[:k]
        e, c = e_b.copy(), c_b.copy(); e[sel] = e_a[sel]; c[sel] = c_b[sel] + c_a[sel]
        es.append(e.mean()); cs.append(c.mean())
    curva.append((np.mean(cs), np.mean(es), np.std(es)))
curva = np.array(curva)

nuestros = {"B BSE barata (principal)": (e_b.mean(), c_b.mean(), baja), "B BSE cara": (e_a.mean(), c_a.mean(), alta),
            "No supervisado": (np.mean([gmm[r]["error_pp"] for r in rois]), c_b.mean(), gmm)}
lineas = ["# Comparadores (externo, 12 regiones)", "", "| Método | error pp | coste medio | cobertura | dentro de 5 pp |", "|---|---|---|---|---|"]
for nombre, (err, coste, filas) in nuestros.items():
    n5 = sum(f["error_pp"] <= 5 for f in filas.values())
    lineas.append(f"| {nombre} | {err:.2f} | {coste:,.0f} | 1,00 | {n5}/12 |")
for nombre, p in oficiales.items():
    lineas.append(f"| starter: {nombre} | {p['mae_pp']:.2f} | {p['cost_proxy']:,.0f} | {p['coverage']:.2f} | ver roi_results del starter |")
n5c = sum(x["constante_err_pp"] <= 5 for x in tabla)
lineas += ["", f"Constante (media de entrenamiento): {n5c}/12 dentro de 5 pp.",
           "Los controles 'siempre bajo/alto', azar y puerta del starter usan SU estimador (Otsu), no B.",
           "El externo no es independiente (el desarrollo usó los 3 especímenes). n efectivo = 3."]
(SALIDA / "comparadores.md").write_text("\n".join(lineas) + "\n")

TEXTOS = {
    "error_coste.png": ["B + mejoras al azar (20 semillas, ±1 desv.)", "media de entrenamiento",
                        ["B BSE barata (principal)", "B BSE cara", "No supervisado"],
                        ["siempre bajo (Otsu)", "siempre alto (Otsu)", "azar (Otsu)", "puerta de calidad (Otsu)"],
                        "coste medio por región (proxy dwell × píxeles)", "error de la fracción (pp)",
                        "Evaluación externa: error vs coste (cobertura 100 %; 3 especímenes, no independiente)"],
    "error_vs_cost.png": ["forest + random upgrades (20 seeds, ±1 sd)", "training mean",
                          ["our forest, cheap view (primary)", "our forest, expensive view", "unsupervised"],
                          ["always cheap (Otsu)", "always expensive (Otsu)", "random upgrade (Otsu)", "quality gate (Otsu)"],
                          "mean cost per region (proxy: dwell × pixels)", "fraction error (pp)",
                          "Held-out error vs cost (100% coverage; 3 specimens, not independent)"],
}
for archivo, (t_azar, t_media, t_nuestros, t_starter, t_x, t_y, t_titulo) in TEXTOS.items():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.plot(curva[:, 0], curva[:, 1], color="0.35", label=t_azar)
    ax.fill_between(curva[:, 0], curva[:, 1] - curva[:, 2], curva[:, 1] + curva[:, 2], color="0.7", alpha=0.35)
    ax.axhline(oficiales["training_mean"]["mae_pp"], ls="--", color="k", label=t_media)
    for nombre, (err, coste, _) in zip(t_nuestros, nuestros.values()):
        ax.scatter(coste, err, s=110, zorder=3, label=f"{nombre}: {err:.2f}")
    for nombre, etiqueta in zip(["always_low", "always_high", "random_upgrade", "quality_gate"], t_starter):
        ax.scatter(oficiales[nombre]["cost_proxy"], oficiales[nombre]["mae_pp"], marker="x", s=80, label=f"{etiqueta}: {oficiales[nombre]['mae_pp']:.2f}")
    ax.set_xscale("log"); ax.set_xlabel(t_x); ax.set_ylabel(t_y); ax.set_title(t_titulo)
    ax.legend(fontsize=8, ncol=2); fig.tight_layout(); fig.savefig(SALIDA / archivo, dpi=150); plt.close(fig)
print("\n".join(lineas))
print("salidas en", SALIDA.relative_to(RAIZ))
