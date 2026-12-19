"""Static (single-frame) comparison: every method sees the identical organizer mask on each image.

run(split, mask_ids, methods) -> list of per (image, mask, method) records scored by the organizer
evaluator on the missing pixels.  `methods` maps a name to f(obs, mask) -> recon or (recon, std).
"""
from __future__ import annotations

import csv
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import data, masks, metrics

_METHODS = {}


def mask_digest(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16]


def _one(args):
    rec, mask_ids, names, base = args
    raw = data.read_raw(rec["name"])
    g = data.gray(raw)
    rows = []
    for mid in mask_ids:
        mask = masks.make(mid, rec["name"], g.shape, base)
        if not mask.any() or mask.all():
            continue
        obs = np.where(mask, np.nan, g)
        for mn in names:
            res = _METHODS[mn](obs, mask)
            recon, std = res if isinstance(res, tuple) else (res, None)
            s = metrics.score(raw, recon, mask, std)
            rows.append(dict(image=rec["name"], group=rec["group"], split=rec["split"], mask=mid,
                             mask_family=masks.FAMILY[mid], mask_seed=masks.cli_seed(rec["name"].rsplit(".", 1)[0], masks.SUITE[mid][0], base),
                             mask_sha=mask_digest(mask), method=mn, **s))
    return rows


def run(split, mask_ids, methods, base=0, workers=8, limit=None, stride=1):
    """methods: {name: callable}.  Uses fork so closures (models, calibrators) are inherited."""
    global _METHODS
    _METHODS = dict(methods)
    recs = data.images(split)[::stride][:limit]
    jobs = [(r, list(mask_ids), list(methods), base) for r in recs]
    if workers <= 1:
        out = [_one(j) for j in jobs]
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            out = list(ex.map(_one, jobs, chunksize=2))
    return [r for rows in out for r in rows]


def save(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
