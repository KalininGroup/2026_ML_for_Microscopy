"""Feature table of every FIB-SEM label: one row per (image, slot), quality features and `ctx_` context columns.

Each row depends on one image and one label only (`hack.features.fibsem_features`); `key.csv` is never read.
Runs on any folder laid out like the organisers' data (data.csv with image and label_A..D), so it runs unchanged on
the hidden test set.

Writes `$RESULTS_DIR/<user>/fibsem/features.parquet`.

Usage:
    uv run python scripts/fibsem_features.py [--jobs 8] [--limit 5]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from joblib import Parallel, delayed

from hack.common import paths
from hack.features import fibsem as F
from hack.features import fibsem_checks as C
from hack.features.fibsem_features import features, image_context, quality_columns


def run(image_id: str) -> list[dict]:
    im = F.load_fibsem(image_id)
    grad = C.gradient(im.image, im.pixel_nm)
    ctx = image_context(im.image, im.pixel_nm, grad) | {"ctx_bit_depth": float(im.bit_depth)}
    cracks = C.crack_candidates(im.image, im.pixel_nm)
    return [{"dataset": "fibsem", "volume": image_id, "pred_id": slot}
            | features(im.image, label, im.pixel_nm, grad, ctx, cracks)
            for slot, label in im.labels.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N images only, for a quick check")
    args = ap.parse_args()

    ids = F.image_ids()[: args.limit]
    t = time.time()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run)(i) for i in ids)
    df = pd.DataFrame([r for rs in rows for r in rs])
    ctx = sorted(c for c in df.columns if c.startswith("ctx_"))
    df = df[["dataset", "volume", "pred_id"] + quality_columns(df.columns) + ctx]
    out = paths.results("fibsem", "features.parquet")
    df.to_parquet(out, index=False)
    print(f"{len(df)} labels, {len(quality_columns(df.columns))} quality features, {len(ctx)} context columns, "
          f"{time.time() - t:.0f} s -> {out}")


if __name__ == "__main__":
    main()
