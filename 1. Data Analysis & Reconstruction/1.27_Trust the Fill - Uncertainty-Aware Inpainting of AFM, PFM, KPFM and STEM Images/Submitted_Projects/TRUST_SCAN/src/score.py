"""Puntua en el servidor usando los parametros ya calibrados (out/params_<ds>.json).

Uso:  python score.py afm_height [stem ...]
"""
import json
import os
import sys

import numpy as np

from data import DATA_DIR, DATASETS, OUT_DIR, ch, load
from uncertainty import predict


def score(ds):
    data, manifest = load(ds)
    with open(os.path.join(OUT_DIR, f"params_{ds}.json")) as f:
        params = json.load(f)
    preds = {}
    for sid, d in data.items():
        masked = np.array(d["masked"], dtype=np.float64)
        mean, std = predict(masked, params[manifest[sid]["mask_kind"]])
        preds[sid] = {"mean": mean, "std": std}
    res = ch.check(preds, ds, data_dir=DATA_DIR, verbose=True, show_maps=False)
    res.pop("maps", None)
    with open(os.path.join(OUT_DIR, f"check_{ds}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for ds in [a for a in sys.argv[1:] if a in DATASETS] or DATASETS:
        score(ds)
