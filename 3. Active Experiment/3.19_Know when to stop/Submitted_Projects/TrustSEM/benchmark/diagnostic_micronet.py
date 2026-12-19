# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Same diagnostic as diagnostic_iou.py (within-specimen and cross-specimen), with the M1 features. It is not another configuration."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates"), str(AQUI.parent / "repos/michack3-reliable-sem/src")]
os.environ["EXTRA"] = "0"
import micronet_m1 as m1
import harness

ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
rng = np.random.default_rng(m1.SEMILLA)
train, test = {}, {}
for r in ds.regions:
    lab = np.asarray(ds.label(r["roi"])).astype(bool)
    img = ds.image(r["roi"], "bse_low")
    i = rng.choice(lab.size, m1.PIXELES_POR_IMAGEN, replace=False)
    j = np.random.default_rng(m1.SEMILLA + 1).choice(lab.size, m1.SUBMUESTRA_PREDICCION, replace=False)
    train[r["roi"]] = (m1._rasgos_en(img, i), lab.reshape(-1)[i])
    test[r["roi"]] = (m1._rasgos_en(img, j), lab.reshape(-1)[j])


def entrenar(regs):
    return RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=30, class_weight="balanced",
                                  n_jobs=-1, random_state=m1.SEMILLA).fit(
        np.concatenate([train[r["roi"]][0] for r in regs]), np.concatenate([train[r["roi"]][1] for r in regs]))


def medir(m, r):
    x, y = test[r["roi"]]
    p = m.predict_proba(x)[:, 1] > 0.5
    return {"iou": (p & y).sum() / max((p | y).sum(), 1), "err": 100 * abs(p.mean() - y.mean())}


filas = []
especimenes = sorted({r["specimen"] for r in ds.regions})
for s in especimenes:
    propias = [r for r in ds.regions if r["specimen"] == s]
    for r in propias:
        filas.append({"regimen": "intra", "entrena": s, "roi": r["roi"],
                      **medir(entrenar([x for x in propias if x is not r]), r)})
    m = entrenar(propias)
    for r in ds.regions:
        if r["specimen"] != s:
            filas.append({"regimen": "cruzado", "entrena": s, "roi": r["roi"], **medir(m, r)})
with (AQUI / "results/iou_micronet_m1.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
for nombre, ruta in (("B (base)", "results/iou_bse_low.csv"), ("MicroNet", "results/iou_micronet_m1.csv")):
    R = list(csv.DictReader((AQUI / ruta).open()))
    for reg in ("intra", "cruzado"):
        g = [x for x in R if x["regimen"] == reg]
        e = [float(x["err"]) if "err" in x else abs(float(x["sesgo_pp"])) for x in g]
        print(f"{nombre:9s} {reg:8s} IoU={np.mean([float(x['iou']) for x in g]):.3f}  |error fracción|={np.mean(e):5.2f} pp")
