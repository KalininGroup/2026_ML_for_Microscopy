"""Local NPZ I/O from the organizer's challenge 1.27 scoring_client.py.

Copyright (c) 2026 Kalinin Group at UT Knoxville. See licenses/organizer-MIT.txt.
Source: KalininGroup/2026_ML_for_Microscopy, commit 1f534a229ef7a149782220b2094428c85e434ff6.
The two routines below are copied verbatim. The network client is omitted.
"""

import json
import os

import numpy as np


def load_data(dataset, data_dir="data"):
    """{id: {"masked": 2D (NaN = missing), "mask": 2D bool, True = missing}}, {id: manifest entry}"""
    z = np.load(os.path.join(data_dir, f"{dataset}.npz"))
    data = {}
    for key in z.files:
        sid, field = key.rsplit("__", 1)
        data.setdefault(sid, {})[field] = z[key]
    with open(os.path.join(data_dir, f"{dataset}_manifest.json")) as f:
        manifest = {e["id"]: e for e in json.load(f)}
    return data, manifest


def pack_predictions(predictions, data):
    """Keep only missing-pixel values -> small .npz payload. Checks shapes and values."""
    payload = {}
    missing = [sid for sid in data if sid not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no prediction, e.g. {missing[:3]}")
    for sid, d in data.items():
        p = predictions[sid]
        mean, std = np.asarray(p["mean"]), np.asarray(p["std"])
        if mean.shape != d["mask"].shape or std.shape != d["mask"].shape:
            raise ValueError(f"{sid}: mean/std must have shape {d['mask'].shape}")
        m = d["mask"].astype(bool)
        mu, sd = mean[m].astype(np.float32), std[m].astype(np.float32)
        if not (np.isfinite(mu).all() and np.isfinite(sd).all()):
            raise ValueError(f"{sid}: mean/std contain NaN or inf at missing pixels")
        if (sd < 0).any():
            raise ValueError(f"{sid}: std must be >= 0")
        payload[f"{sid}__mean"] = mu
        payload[f"{sid}__std"] = sd
    return payload
