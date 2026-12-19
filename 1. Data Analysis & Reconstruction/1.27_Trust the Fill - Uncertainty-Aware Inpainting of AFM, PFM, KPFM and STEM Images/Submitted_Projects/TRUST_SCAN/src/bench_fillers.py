"""M2 - compara los rellenadores clasicos con huecos sinteticos sobre pixeles conocidos.

Para cada conjunto y tipo de hueco, crea huecos sinteticos (con fracciones reales del manifest),
rellena con cada metodo y reporta nrmse/ssim. Guarda out/bench_fillers.json.
"""
import json
import os
import sys
import time

import numpy as np

from data import DATASETS, MASK_KINDS, OUT_DIR, kind_fractions, known_image, load
from evaluate import average, metrics
from fillers import FILLERS
from masks import synthetic_split


def bench(dataset, per_kind=6, seed=0):
    data, manifest = load(dataset)
    fr = kind_fractions(manifest)
    rng = np.random.default_rng(seed)
    ids = sorted(data)
    res = {}
    for kind in MASK_KINDS:
        fracs = fr.get(kind) or [float(np.median([f for v in fr.values() for f in v]))]
        scores = {n: [] for n in FILLERS}
        for t in range(per_kind):
            sid = ids[int(rng.integers(len(ids)))]
            img = known_image(data[sid])
            frac = float(rng.choice(fracs))
            masked, syn = synthetic_split(img, kind, frac, rng)
            if syn.sum() < 20:
                continue
            truth = np.where(np.isnan(img), np.nanmean(img), img)
            for name, fn in FILLERS.items():
                filled = fn(masked)
                filled = np.where(np.isnan(filled), np.nanmean(img), filled)
                std = np.full_like(filled, 0.05 * (np.nanmax(img) - np.nanmin(img)))
                scores[name].append(metrics(truth, filled, std, syn))
        res[kind] = {n: average(v) for n, v in scores.items() if v}
    return res


def main():
    names = sys.argv[1:] or DATASETS
    os.makedirs(OUT_DIR, exist_ok=True)
    allres = {}
    for ds in names:
        t0 = time.time()
        allres[ds] = bench(ds)
        print(f"\n== {ds} ({time.time() - t0:.0f}s) nrmse por tipo de hueco ==")
        for kind, r in allres[ds].items():
            line = "  ".join(f"{n}={m['nrmse']:.3f}" for n, m in r.items())
            best = min(r, key=lambda n: r[n]["nrmse"])
            print(f"{kind:<15}{line}   -> mejor: {best}")
    with open(os.path.join(OUT_DIR, "bench_fillers.json"), "w") as f:
        json.dump(allres, f, indent=2)


if __name__ == "__main__":
    main()
