# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Figure 1 of the report: error-cost-coverage (3 panels). Only reads saved results; evaluates nothing new."""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "benchmark/results"
AZUL, VERDE, AMBAR, GRIS, ROJO = "#171717", "#A33D2D", "#4d4d4d", "#4d4d4d", "#555555"   # sober: black, rust red, greys (darkened on 17 Dec so they read well in print)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10.5})
lee = lambda p: [dict(r, error_pp=float(r["error_pp"]), cost=float(r["cost"])) for r in csv.DictReader(open(p))]
baja, alta = lee(RES / "externo_B_baja/filas.csv"), lee(RES / "externo_B_alta/filas.csv")
esp = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
mae = lambda rows: np.mean([np.mean([r["error_pp"] for r in rows if r["specimen"] == s]) for s in esp])

# official starter controls (from comparadores.md)
ctrl = {}
for fila in open(RES / "reproduccion/comparadores.md"):
    m = re.match(r"\| starter: (\w+) \| ([\d.]+) \| ([\d,]+) \|", fila)
    if m: ctrl[m[1]] = (float(m[2]), float(m[3].replace(",", "")))
no_sup = float(re.search(r"\| No supervisado \| ([\d.]+) \|", open(RES / "reproduccion/comparadores.md").read())[1])

fig, ax = plt.subplots(1, 3, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
# ---- A: error versus cost (held-out evaluation, 100 % coverage)
a = ax[0]
c_baja, c_alta = np.mean([r["cost"] for r in baja]), np.mean([r["cost"] for r in alta])
rng = np.random.default_rng(0)
ks = np.arange(0, 13)
curva = []
for k in ks:
    v = []
    for _ in range(1000):
        sel = set(rng.choice(12, k, replace=False).tolist())
        v.append(mae([alta[i] if i in sel else baja[i] for i in range(12)]))
    curva.append((np.mean(v), np.std(v)))
x = [c_baja + k / 12 * c_alta for k in ks]; m_, s_ = np.array(curva).T
a.fill_between(x, m_ - s_, m_ + s_, color="0.85"); a.plot(x, m_, color=GRIS, lw=1.5)
a.text(1.1e6, 11.0, "our forest + random upgrades", color=GRIS, fontsize=8.5)
a.axhline(ctrl["training_mean"][0], color="k", ls="--", lw=1.2)
a.text(4.4e5, ctrl["training_mean"][0] + 0.12, "training mean (constant) 14.26", fontsize=8.5)
puntos = [(c_baja, mae(baja), "forest, cheap view 11.82", AZUL, "o", (10, -15)), (c_alta, mae(alta), "forest, expensive\n11.13", VERDE, "o", (-62, 24)),
          (4.19e5, no_sup, "unsupervised 12.01", AMBAR, "o", (10, 5))]
for cx, cy, t, c, mk, off in puntos:
    a.scatter(cx, cy, s=95, color=c, zorder=4, edgecolor="white", linewidth=1); a.annotate(t, (cx, cy), xytext=off, textcoords="offset points", fontsize=8.5, color=c, fontweight="bold")
OFF = {"always_low": (6, 5), "always_high": (-6, -24), "random_upgrade": (-62, -24), "quality_gate": (-6, 7)}
for k, t in (("always_low", "always cheap (Otsu)"), ("always_high", "always expensive (Otsu)"), ("random_upgrade", "random upgrade (Otsu)"), ("quality_gate", "quality gate (Otsu)")):
    e, cs = ctrl[k]; a.scatter(cs, e, marker="x", s=55, color=ROJO, zorder=3)
    a.annotate(t, (cs, e), xytext=OFF[k], textcoords="offset points", fontsize=7.5, color=ROJO)
a.set_xscale("log"); a.set_xlim(3.3e5, 2.6e7); a.set_ylim(10.4, 16.4)
a.set_xlabel("mean cost per region (proxy: dwell x pixels)"); a.set_ylabel("fraction error (pp)")
a.set_title("A  Error vs cost (held-out, 100 % coverage)", loc="left"); a.grid(color="0.93", lw=0.6); a.set_axisbelow(True)

# ---- B and C: error and wrong stops versus coverage (internal bench)
base = lee(RES / "figura/interno_base.csv")
dec = list(csv.DictReader(open(RES / "decision_interno.csv")))
err = np.array([r["error_pp"] for r in base])
senales = {"two tones": (np.array([1 - float(d["eta_low"]) for d in dec]), AZUL),
           "forest ambiguity": (np.array([float(r["risk"]) for r in csv.DictReader(open(RES / "figura/interno_base.csv"))]), VERDE)}
entrena = [base[(g ^ 1) * 4]["specimen"] for g in range(6)]
pliegues = [np.concatenate([np.arange(g * 4, g * 4 + 4) for g in range(6) if entrena[g] == e]) for e in sorted(set(entrena))]
ks = list(range(2, 9)); cobertura = [100 * k / 8 for k in ks]
def curva_senal(riesgo, f):
    return [np.mean([f(err[p][np.argsort(riesgo[p], kind="stable")[:k]]) for p in pliegues]) for k in ks]
def banda_azar(f, n=2000):
    r = np.random.default_rng(1)
    d = np.array([[np.mean([f(err[p][r.permutation(len(p))[:k]]) for p in pliegues]) for k in ks] for _ in range(n)])
    return np.percentile(d, [5, 50, 95], axis=0)
for panel, f, ylab, titulo in ((ax[1], np.mean, "error of accepted answers (pp)", "B  Error vs coverage (internal)"),
                               (ax[2], lambda e: 100 * np.mean(e > 5), "accepted answers off by > 5 pp (%)", "C  Wrong stops vs coverage (internal)")):
    lo, med, hi = banda_azar(f)
    panel.fill_between(cobertura, lo, hi, color="0.88"); panel.plot(cobertura, med, color=GRIS, ls="--", lw=1.3)
    for nombre, (riesgo, c) in senales.items():
        panel.plot(cobertura, curva_senal(riesgo, f), marker="o", color=c, lw=2, ms=5)
    panel.set_xlabel("accepted answers (%)"); panel.set_ylabel(ylab); panel.set_title(titulo, loc="left")
    panel.grid(color="0.93", lw=0.6); panel.set_axisbelow(True)
ax[1].text(27, ax[1].get_ylim()[1] - 0.45, "grey band: random abstention (5-95 %)", fontsize=8.5, color=GRIS)
ax[1].text(29, 10.3, "forest ambiguity", color=VERDE, fontsize=8.5, fontweight="bold")
ax[1].text(29, 17.3, "two tones", color=AZUL, fontsize=8.5, fontweight="bold")
ax[2].text(30, ax[2].get_ylim()[0] + 2, "both signals stay inside the random band:\nnone knows which answer is wrong", fontsize=8.5, color=GRIS)
fig.suptitle("Accepting everything gives 11.8 pp error; neither stop signal shown beats random abstention", fontsize=12, fontweight="bold", y=0.99)
fig.tight_layout()
(RAIZ / "submission").mkdir(exist_ok=True)
fig.savefig(RAIZ / "submission/fig1_error_cost_coverage.png", dpi=220, bbox_inches="tight")
print("guardado submission/fig1_error_cost_coverage.png")
