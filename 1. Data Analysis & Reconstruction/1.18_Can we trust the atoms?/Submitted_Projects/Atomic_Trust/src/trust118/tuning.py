"""Detector thresholds tuned on dev-calib *raw* images, then frozen.

Tuning on raw images only (all noise levels pooled) keeps the fixed detector neutral with
respect to the enhancers: no enhancer gets a detector tuned in its favour. The values live in
`cache118/tuning/tuned.json` and enter the freeze fingerprint.
"""

import itertools
import json

import numpy as np

from . import config, evaluate
from .data import manifest, read_image

_TUNED = None


def _path():
    return config.CACHE / "tuning" / "tuned.json"


def defaults():
    v2 = config.DETECTORS["v2"]
    return {"v2": dict(v2), "heat_threshold": config.NET["heat_threshold"]}


def current():
    """Tuned parameters if the tuning stage has run, else defaults."""
    global _TUNED
    if _TUNED is None:
        p = _path()
        _TUNED = json.loads(p.read_text()) if p.exists() else defaults()
    return _TUNED


def save(params):
    global _TUNED
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(params, indent=1))
    _TUNED = params


def _pooled_f1(items, mask_fn):
    tp = fp = fn = 0
    for d, ref in items:
        m = evaluate.metrics(d["xy"][mask_fn(d)], ref)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
    return 2 * tp / max(2 * tp + fp + fn, 1)


def tune(ds_name, ds_dir):
    """Grid-search v2 (prominence, height) and the heatmap keep threshold on dev-calib raw."""
    from .store import Store
    if _path().exists():
        return current()
    st = Store(ds_name)
    df = manifest(ds_dir, "dev-calib")
    refs = {r.image_id: read_image(ds_dir, r)[1] for r in df.itertuples()}
    params = defaults()
    log = {}
    items = [(st.load("det", "v2", "raw", "main", i), refs[i]) for i in df.image_id]
    grid = list(itertools.product(np.round(np.arange(0.04, 0.32, 0.02), 2),
                                  np.round(np.arange(0.20, 0.72, 0.05), 2)))
    scores = [_pooled_f1(items, lambda d, p=p, h=h: (d["score"] >= p) & (d["height"] >= h))
              for p, h in grid]
    best = int(np.argmax(scores))
    params["v2"]["prom_threshold"], params["v2"]["bg_threshold"] = map(float, grid[best])
    log["v2_dev_calib_raw_f1"] = float(scores[best])
    if st.has("det", "heat", "raw", "main", df.image_id.iloc[0]):
        items = [(st.load("det", "heat", "raw", "main", i), refs[i]) for i in df.image_id]
        thr = np.round(np.arange(0.10, 0.92, 0.05), 2)
        scores = [_pooled_f1(items, lambda d, t=t: d["score"] >= t) for t in thr]
        params["heat_threshold"] = float(thr[int(np.argmax(scores))])
        log["heat_dev_calib_raw_f1"] = float(max(scores))
    params["log"] = log
    save(params)
    return params
