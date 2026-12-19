"""Edge and texture features of every placenta prediction (hack.features.placenta_image). Reads no ground truth.

Uses every 8th z slice. Writes `results/<user>/global_score/placenta_features.parquet`, one row per prediction file:
`dataset, volume, pred_id, size` (tissue voxels in the slices used) the edge score, and the texture ratio (a warning, not part of the score).

Usage:
    uv run python scripts/placenta_features.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from hack.common import paths
from hack.common.io import read_tiff
from hack.common.roi import list_rois, load_roi
from hack.features.placenta_image import gradient, image_features, texture

STEP = 8


def run(volume: str) -> list[dict]:
    roi = load_roi("placenta", volume)
    image = np.array(roi.image()[::STEP], dtype=np.float32)
    tex, grad = texture(image), gradient(image)
    rows = []
    for pid, path in roi.pred_paths.items():
        mask = np.array(read_tiff(path)[::STEP]) > 0
        rows.append({"dataset": "placenta", "volume": volume, "pred_id": pid, "size": int(mask.sum())}
                    | image_features(tex, grad, mask))
    print(f"{volume}: {len(rows)} predictions", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8, help="volumes in parallel")
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run, list_rois("placenta")) for r in part]
    out = paths.results("global_score", "placenta_features.parquet")
    pd.DataFrame(rows).sort_values(["volume", "pred_id"]).to_parquet(out, index=False)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
