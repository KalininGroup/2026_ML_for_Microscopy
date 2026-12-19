"""Export per-pixel error maps and self-contained HTML comparisons."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

TEMPLATE = Path(__file__).with_name("review.html")


def pack(array):
    if array.ndim == 3:
        array = array[:, :, ::-1]  # OpenCV writes BGR
    ok, buf = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def hotspots(risk, threshold):
    # Rank 128 px square windows by flagged area, suppress overlapping windows.
    size = 128
    grid = cv2.integral((risk >= threshold).astype("uint8"))
    counts = (
        grid[size:, size:]
        - grid[:-size, size:]
        - grid[size:, :-size]
        + grid[:-size, :-size]
    )
    result = []
    for _ in range(3):
        y, x = np.unravel_index(counts.argmax(), counts.shape)
        if counts[y, x] == 0:
            break
        result.append(dict(x=int(x), y=int(y), flagged=int(counts[y, x])))
        counts[max(y - size + 1, 0) : y + size, max(x - size + 1, 0) : x + size] = 0
    return result


def render(dst, records, t, assets):
    meta = dict(records=records, threshold=t, assets=assets)
    dst.write_text(
        TEMPLATE.read_text(encoding="utf-8").replace(
            "__DATA__", json.dumps(meta, separators=(",", ":"))
        )
    )


def risk(p, m):
    # Identical candidate labels always give the same error probability.
    value = np.take_along_axis(p, m[None], axis=0)[0]
    return np.rint(
        255
        * (1 - value.astype("float32") / np.maximum(p.sum(axis=0, dtype=np.float32), 1))
    ).astype("uint8")


def alternate(p, m):
    z = p.copy()
    z = np.where(np.arange(5)[:, None, None] == m[None], -1, z.astype("int16"))
    return z.argmax(0).astype("uint8")


def viewdata(item):
    return dict(
        error_type=item["type"],
        missed_pct_if_present=item["missed_if_present"],
        extra_pct=item["extra"],
    )
