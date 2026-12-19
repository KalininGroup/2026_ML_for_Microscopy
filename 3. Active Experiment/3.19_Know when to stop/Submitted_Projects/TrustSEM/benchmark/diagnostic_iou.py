#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Pixel-by-pixel diagnostic of classifier B (see PROTOCOL-SE-BSE.md). Training/internal only.

Usage: diagnostic_iou.py bse_low [se_low ...]   (views whose features are concatenated)
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.ensemble import RandomForestClassifier

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates")]
os.environ["EXTRA"] = "0"
import claude_code_r2 as b          # same features and hyperparameters as B
import harness

ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
VISTAS = sys.argv[1:] or ["bse_low"]


def rasgos(roi):
    f = np.concatenate([b._rasgos(b.normalize(ds.image(roi, v))) for v in VISTAS], axis=-1)
    return f.reshape(-1, f.shape[-1])


cache = {r["roi"]: (rasgos(r["roi"]), np.asarray(ds.label(r["roi"])).astype(bool)) for r in ds.regions}


def entrenar(regiones):
    rng = np.random.default_rng(b.SEMILLA)
    xs, ys = [], []
    for r in regiones:
        f, lab = cache[r["roi"]]
        i = rng.choice(lab.size, size=b.PIXELES_POR_IMAGEN, replace=False)
        xs.append(f[i]); ys.append(lab.reshape(-1)[i])
    return RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH,
                                  min_samples_leaf=b.MIN_SAMPLES_LEAF, class_weight="balanced",
                                  n_jobs=-1, random_state=b.SEMILLA).fit(np.concatenate(xs), np.concatenate(ys))


def medir(bosque, r):
    f, lab = cache[r["roi"]]
    idx = np.random.default_rng(b.SEMILLA + 1).choice(lab.size, size=b.SUBMUESTRA_PREDICCION, replace=False)
    pred = bosque.predict_proba(f[idx])[:, 1] > 0.5
    y = lab.reshape(-1)[idx]
    k = np.ones((3, 3), bool)
    borde = (binary_dilation(lab, k, 3) & ~binary_erosion(lab, k, 3)).reshape(-1)[idx]
    mal = pred != y
    return {"iou": float((pred & y).sum() / max((pred | y).sum(), 1)), "real": float(y.mean()),
            "pred": float(pred.mean()), "sesgo_pp": float(100 * (pred.mean() - y.mean())),
            "err_borde": float(mal[borde].mean()), "err_cuerpo": float(mal[~borde].mean())}


filas = []
especimenes = sorted({r["specimen"] for r in ds.regions})
for s in especimenes:
    propias = [r for r in ds.regions if r["specimen"] == s]
    for r in propias:  # INTRA: leaves one whole region out
        m = entrenar([x for x in propias if x["roi"] != r["roi"]])
        filas.append({"regimen": "intra", "entrena": s, "evalua": r["specimen"], "roi": r["roi"], **medir(m, r)})
    m = entrenar(propias)  # CROSS-SPECIMEN
    for r in ds.regions:
        if r["specimen"] != s:
            filas.append({"regimen": "cruzado", "entrena": s, "evalua": r["specimen"], "roi": r["roi"], **medir(m, r)})

salida = AQUI / "results" / ("iou_" + "+".join(VISTAS) + ".csv")
with salida.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)

print("vistas:", VISTAS)
for reg in ("intra", "cruzado"):
    for s in especimenes + ["TODOS"]:
        g = [x for x in filas if x["regimen"] == reg and s in (x["evalua"], "TODOS")]
        m = lambda c: np.mean([x[c] for x in g])
        print(f"{reg:8s} {s:12s} IoU={m('iou'):.3f} (trivial {m('real'):.3f}) |err frac|={np.mean([abs(x['sesgo_pp']) for x in g]):5.2f} pp "
              f"sesgo={m('sesgo_pp'):+6.2f} mal_borde={m('err_borde'):.2f} mal_cuerpo={m('err_cuerpo'):.2f}")
