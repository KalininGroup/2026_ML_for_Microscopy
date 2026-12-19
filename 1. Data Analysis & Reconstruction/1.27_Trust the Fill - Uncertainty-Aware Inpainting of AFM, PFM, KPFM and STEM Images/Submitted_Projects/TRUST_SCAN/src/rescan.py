"""M5 - simulacion de re-escaneo guiado por incertidumbre (version simple).

Estado inicial: se escanearon solo las filas pares (50 % de lineas saltadas, como en los datos reales).
Con un presupuesto de B filas extra se comparan tres estrategias para elegir cuales volver a medir:
  - uncertainty: las filas con mayor incertidumbre total (sigma sumada sobre los pixeles faltantes)
  - uniform:     filas faltantes equiespaciadas
  - random:      filas faltantes al azar
Se mide el nrmse sobre los pixeles que siguen faltando y que eran conocidos en la imagen original.
Para ir rapido usa solo los rellenadores rapidos (el canal 'biharmonic' se sustituye por 'linear').

Uso:  python rescan.py [dataset ...]
"""
import json
import os
import sys

import numpy as np

from data import DATASETS, OUT_DIR, known_image, load
from fillers import FILLERS
from uncertainty import NAMES, predict_from_stack

BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]  # fraccion de las filas faltantes que se re-miden
FAST = ["linear", "normconv", "column"]


def fast_stack(masked):
    mu = np.nanmean(masked)
    d = {n: np.nan_to_num(FILLERS[n](masked), nan=mu) for n in FAST}
    return np.stack([d["linear"] if n == "biharmonic" else d[n] for n in NAMES])


def choose(strategy, sigma, missing_rows, k, rng):
    if k <= 0:
        return np.array([], int)
    if strategy == "uncertainty":
        score = sigma[missing_rows].sum(axis=1)
        return missing_rows[np.argsort(-score)[:k]]
    if strategy == "random":
        return rng.choice(missing_rows, size=k, replace=False)
    idx = np.linspace(0, len(missing_rows) - 1, k).round().astype(int)
    return missing_rows[idx]


def simulate(ds, n_images=6, seed=0):
    data, _ = load(ds)
    with open(os.path.join(OUT_DIR, f"params_{ds}.json")) as f:
        params = json.load(f)["scan_lines"]
    rng = np.random.default_rng(seed)
    ids = sorted(data)
    chosen = [ids[i] for i in rng.choice(len(ids), size=min(n_images, len(ids)), replace=False)]
    res = {s: {b: [] for b in BUDGETS} for s in ("uncertainty", "uniform", "random")}
    for sid in chosen:
        truth_all = known_image(data[sid])
        orig_known = ~np.isnan(truth_all)
        R = float(np.nanmax(truth_all) - np.nanmin(truth_all)) or 1.0
        base = truth_all.copy()
        base[1::2, :] = np.nan  # se saltan las filas impares
        missing_rows = np.arange(1, base.shape[0], 2)
        _, sigma0 = predict_from_stack(base, fast_stack(base), params)
        for strat in res:
            for b in BUDGETS:
                k = int(round(b * len(missing_rows)))
                rows = choose(strat, sigma0, missing_rows, k, rng)
                cur = base.copy()
                cur[rows, :] = truth_all[rows, :]
                mean, _ = predict_from_stack(cur, fast_stack(cur), params)
                still = np.isnan(cur) & orig_known
                err = (mean - np.where(np.isnan(truth_all), 0, truth_all))[still]
                res[strat][b].append(float(np.sqrt(np.mean(err ** 2)) / R))
    return {s: {str(b): float(np.mean(v)) for b, v in d.items()} for s, d in res.items()}


def saving_statement(curves):
    """Cuantas filas extra necesita 'uniform' para igualar el error de 'uncertainty' al 20 % de presupuesto."""
    u = curves["uncertainty"]["0.2"]
    for b in BUDGETS:
        if curves["uniform"][str(b)] <= u:
            return b
    return None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    names = [a for a in sys.argv[1:] if a in DATASETS] or DATASETS
    allc = {}
    for ds in names:
        c = simulate(ds)
        allc[ds] = c
        print(f"\n== {ds}: nrmse vs. fraccion de filas faltantes re-medidas ==")
        print("presupuesto   " + "  ".join(f"{b:>6.0%}" for b in BUDGETS))
        for s, d in c.items():
            print(f"{s:<13} " + "  ".join(f"{d[str(b)]:>6.4f}" for b in BUDGETS))
    path = os.path.join(OUT_DIR, "rescan.json")
    if os.path.exists(path):
        with open(path) as f:
            prev = json.load(f)
        prev.update(allc)
        allc = prev
    with open(path, "w") as f:
        json.dump(allc, f, indent=2)


if __name__ == "__main__":
    main()
