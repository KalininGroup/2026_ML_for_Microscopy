"""M0 - baja los 5 conjuntos del servidor y resume su contenido."""
import json
import os
from collections import Counter

import numpy as np

from data import DATASETS, OUT_DIR, load


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for ds in DATASETS:
        data, manifest = load(ds)
        kinds = Counter(manifest[i]["mask_kind"] for i in data)
        fr = {}
        for i in data:
            fr.setdefault(manifest[i]["mask_kind"], []).append(manifest[i]["missing_fraction"])
        shapes = {tuple(d["masked"].shape) for d in data.values()}
        rngs = [float(np.nanmax(d["masked"]) - np.nanmin(d["masked"])) for d in data.values()]
        summary[ds] = {
            "n_images": len(data),
            "shapes": [list(s) for s in shapes],
            "mask_kinds": dict(kinds),
            "missing_fraction_by_kind": {k: [round(float(np.min(v)), 3), round(float(np.max(v)), 3)] for k, v in fr.items()},
            "data_range_min_max": [min(rngs), max(rngs)],
        }
        print(f"{ds}: {len(data)} imagenes, {dict(kinds)}")
    with open(os.path.join(OUT_DIR, "data_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("resumen guardado en out/data_summary.json")


if __name__ == "__main__":
    main()
