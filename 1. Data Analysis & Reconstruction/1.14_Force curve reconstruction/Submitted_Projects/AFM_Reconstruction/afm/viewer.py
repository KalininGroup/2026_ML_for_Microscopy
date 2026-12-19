"""Offline viewer for the fixed synthetic benchmark. No network access."""

import base64
import json
from pathlib import Path

import numpy as np

from .metrics import LIMITS, passed


def packed(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def write_viewer(out, z, x):
    variants = {}
    for k in (30, 50, 75):
        for name in ("adaptive", "uniform"):
            key = f"{name}-{k}"
            with np.load(out / (key + ".npz"), allow_pickle=False) as d:
                ids = d["rows"]
                variants[key] = {
                    "cols": d["positions"].tolist(),
                    "pred": packed(d["reconstructed"]),
                    "errors": packed(d["errors"]),
                    "fail": (~passed(d["errors"])).tolist(),
                }
    data = {
        "z": z.tolist(),
        "original": packed(x[ids]),
        "ids": ids.tolist(),
        "variants": variants,
        "limits": LIMITS.tolist(),
    }
    template = Path(__file__).with_name("viewer.html").read_text()
    path = out / "index.html"
    path.write_text(
        template.replace(
            "__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":"))
        )
    )
    return path
