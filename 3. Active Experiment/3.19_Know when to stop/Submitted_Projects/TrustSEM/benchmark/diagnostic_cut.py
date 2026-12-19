#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Ideal cut per image and 1-parameter rule (see PROTOCOL-CUT.md). Uses masks: exploratory."""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import harness
from reliable_sem.core import normalize

AQUI = Path(__file__).resolve().parent
ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
info = []
for r in ds.regions:
    a = gaussian_filter(normalize(ds.image(r["roi"], "bse_low")), 2.0).reshape(-1)
    y = np.asarray(ds.label(r["roi"])).reshape(-1).astype(bool)
    mejor = (-1, 0.0, 1)
    for signo in (1, -1):
        s = signo * a
        o = np.argsort(-s, kind="stable")
        tp = np.cumsum(y[o]); n = np.arange(1, y.size + 1)
        iou = tp / (n + y.sum() - tp)
        k = int(np.argmax(iou))
        if iou[k] > mejor[0]:
            mejor = (float(iou[k]), float(a[o[k]]), signo)
    _, aumento, ataque = r["roi"].rsplit("_", 2)
    info.append({"roi": r["roi"], "specimen": r["specimen"], "aumento": aumento, "ataque": ataque,
                 "corte": mejor[1], "polaridad": mejor[2], "iou": mejor[0], "verdad": float(y.mean()), "img": a})

c = np.array([x["corte"] for x in info])
print(f"{'especimen':12s} {'aumento':9s} {'ataque':8s} corte pol IoU")
for x in info:
    print(f"{x['specimen']:12s} {x['aumento']:9s} {x['ataque']:8s} {x['corte']:.2f}  {x['polaridad']:+d} {x['iou']:.2f}")
print("desviacion del corte:", round(float(c.std()), 3), "| media:", round(float(c.mean()), 3))
explica = {}
for g in ("specimen", "aumento", "ataque"):
    medias = {v: np.mean([x["corte"] for x in info if x[g] == v]) for v in {x[g] for x in info}}
    explica[g] = 1 - np.mean([(x["corte"] - medias[x[g]]) ** 2 for x in info]) / c.var()
    print(f"  varianza explicada por {g}: {100 * explica[g]:.0f} %")

reglas = [("R1", None)] + [(f"R2_{g}", g) for g in ("aumento", "ataque") if explica[g] >= 0.5]
pol = 1 if sum(x["polaridad"] for x in info) >= 0 else -1
for nombre, g in reglas:
    filas = []
    for s in sorted({x["specimen"] for x in info}):
        tr = [x for x in info if x["specimen"] == s]
        polaridad = 1 if sum(x["polaridad"] for x in tr) >= 0 else -1
        for x in info:
            if x["specimen"] == s:
                continue
            t = np.mean([z["corte"] for z in tr if g is None or z[g] == x[g]])
            frac = float(np.mean(x["img"] >= t) if polaridad == 1 else np.mean(x["img"] <= t))
            filas.append((x["specimen"], abs(frac - x["verdad"]) * 100))
    por = {s: np.mean([e for k, e in filas if k == s]) for s in sorted({k for k, _ in filas})}
    print(f"{nombre}: MAE desarrollo {np.mean([e for _, e in filas]):.2f} pp | " + " ".join(f"{k}={v:.1f}" for k, v in por.items()))
print("B (referencia): 13.96 | AsCast=15.9 Q980_0h_WC=10.5 Q980_9h_AC=15.4")
with (AQUI / "results" / "corte_ideal.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=[k for k in info[0] if k != "img"], extrasaction="ignore")
    w.writeheader(); w.writerows(info)
