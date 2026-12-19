#!/usr/bin/env python3
# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Ceilings with a "perfect cut" (uses masks; diagnostic only). See PROTOCOL-CEILINGS.md."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI / "candidates")]
os.environ["EXTRA"] = "0"
import claude_code_r2 as b
import harness
from sklearn.ensemble import RandomForestClassifier

ds = harness.Dataset(harness.RAIZ / "repos/michack3-reliable-sem/data/processed")
N = 100000


def mejor_corte(s, y):
    """Maximum IoU over all cuts of the score s (>= cut is positive)."""
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o])
    n = np.arange(1, y.size + 1)
    iou = tp / (n + y.sum() - tp)
    k = int(np.argmax(iou))
    return float(iou[k]), float(100 * (n[k] / y.size - y.mean()))


filas = []
for vista in ("bse_low", "bse_high"):
    cache = {}
    for r in ds.regions:
        a = b.normalize(ds.image(r["roi"], vista))
        f = b._rasgos(a)
        lab = np.asarray(ds.label(r["roi"])).reshape(-1).astype(bool)
        i = np.random.default_rng(12346).choice(lab.size, N, replace=False)
        cache[r["roi"]] = (f.reshape(-1, f.shape[-1]), lab, i, gaussian_filter(a, 2.0).reshape(-1))

    def bosque(regs):
        rng = np.random.default_rng(b.SEMILLA)
        xs, ys = [], []
        for r in regs:
            f, lab, _, _ = cache[r["roi"]]
            j = rng.choice(lab.size, b.PIXELES_POR_IMAGEN, replace=False)
            xs.append(f[j]); ys.append(lab[j])
        return RandomForestClassifier(n_estimators=b.N_ESTIMADORES, max_depth=b.MAX_DEPTH, min_samples_leaf=b.MIN_SAMPLES_LEAF,
                                      class_weight="balanced", n_jobs=-1, random_state=b.SEMILLA).fit(np.concatenate(xs), np.concatenate(ys))

    def anotar(metodo, r, iou, err):
        filas.append({"vista": vista, "metodo": metodo, "specimen": r["specimen"], "roi": r["roi"], "iou": iou, "sesgo_pp": err})

    for r in ds.regions:
        f, lab, i, inten = cache[r["roi"]]
        iou, err = max((mejor_corte(inten[i], lab[i]), mejor_corte(-inten[i], lab[i])))
        anotar("I", r, iou, err)
    for s in sorted({r["specimen"] for r in ds.regions}):
        propias = [r for r in ds.regions if r["specimen"] == s]
        m = bosque(propias)
        for r in ds.regions:
            if r["specimen"] != s:
                f, lab, i, _ = cache[r["roi"]]
                p = m.predict_proba(f[i])[:, 1]
                anotar("Bx", r, *mejor_corte(p, lab[i]))
                anotar("Bx@0.5", r, float((p[lab[i]] > .5).sum() / max(((p > .5) | lab[i]).sum(), 1)), float(100 * ((p > .5).mean() - lab[i].mean())))
        for r in propias:
            m2 = bosque([x for x in propias if x["roi"] != r["roi"]])
            f, lab, i, _ = cache[r["roi"]]
            anotar("Bi", r, *mejor_corte(m2.predict_proba(f[i])[:, 1], lab[i]))

with (AQUI / "results" / "techos.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
for vista in ("bse_low", "bse_high"):
    print(vista)
    for met in ("I", "Bx@0.5", "Bx", "Bi"):
        g = [x for x in filas if x["vista"] == vista and x["metodo"] == met]
        por = {s: np.mean([abs(x["sesgo_pp"]) for x in g if x["specimen"] == s]) for s in sorted({x["specimen"] for x in g})}
        print(f"  {met:7s} IoU={np.mean([x['iou'] for x in g]):.3f} err={np.mean(list(por.values())):5.2f} pp  " + " ".join(f"{s}={v:.1f}" for s, v in por.items()))
