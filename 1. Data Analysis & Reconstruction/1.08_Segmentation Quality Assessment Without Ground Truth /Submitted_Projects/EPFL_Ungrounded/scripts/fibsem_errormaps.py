"""Error map and review list of every FIB-SEM label, from checks 1-7 (T011, check 7 T029).

For each label, every check gives a map that is 0 where the label looks fine (`fibsem_checks`). This script writes:
- the error map (CONTRACTS.md): `$RESULTS_DIR/<user>/errormaps/<image_id>_pred_<slot>.tif`, float32, same shape as the
  label, the number of checks that flag each pixel (0 = confident). Checks are counted, not weighted: their own
  maps are in different units (nm of offset, flags). Saved with zlib compression, since most pixels are 0;
- the review list: `$RESULTS_DIR/<user>/fibsem/review.parquet` and `review.csv`, one row per connected suspect region
  of one check, with its area in nm^2, centre and bounding box in pixels, ranked by area within each label. Regions
  smaller than `--min-nm2` are left out (one-pixel edge offsets would otherwise flood the list).

Each label is read with its image only, never with the other labels; `key.csv` is never read.

Usage:
    uv run python scripts/fibsem_errormaps.py [--jobs 8] [--limit 5] [--min-nm2 20000]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed

from hack.common import paths
from hack.features import fibsem as F
from hack.features import fibsem_checks as C


def run(image_id: str, min_nm2: float, out_dir: Path | None = None) -> list[pd.DataFrame]:
    """Write the error maps of the four labels of one image (to `out_dir`, default `$RESULTS_DIR/<user>/errormaps`)
    and return their suspect regions."""
    im = F.load_fibsem(image_id)
    grad = C.gradient(im.image, im.pixel_nm)
    cracks = C.crack_candidates(im.image, im.pixel_nm)
    parts = []
    for slot, label in im.labels.items():
        _, maps = C.run_label_checks(label, im.image, im.pixel_nm)
        _, image_maps = C.run_image_checks(label, im.image, im.pixel_nm, grad, cracks)
        maps |= image_maps
        total = np.zeros(label.shape, np.float32)
        for name, m in maps.items():
            total += m > 0
            r = C.regions(m, im.pixel_nm, min_nm2)
            if len(r):
                parts.append(r.assign(image_id=image_id, slot=slot, check=name))
        fname = f"{image_id}_pred_{slot}.tif"
        tifffile.imwrite(out_dir / fname if out_dir else paths.results("errormaps", fname), total, compression="zlib")
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N images only, for a quick check")
    ap.add_argument("--min-nm2", type=float, default=20_000.0, help="smallest region kept in the review list")
    args = ap.parse_args()

    ids = F.image_ids()[: args.limit]
    t = time.time()
    parts = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run)(i, args.min_nm2) for i in ids)
    df = pd.concat([p for ps in parts for p in ps], ignore_index=True)
    df = df.sort_values(["image_id", "slot", "area_nm2"], ascending=[True, True, False])
    df["rank"] = df.groupby(["image_id", "slot"]).cumcount() + 1
    cols = ["image_id", "slot", "rank", "check", "area_nm2", "row", "col", "top", "left", "bottom", "right"]
    df = df[cols].reset_index(drop=True)
    df.to_parquet(paths.results("fibsem", "review.parquet"), index=False)
    df.to_csv(paths.results("fibsem", "review.csv"), index=False, float_format="%.1f")
    per_label = df.groupby(["image_id", "slot"]).size()
    print(f"{len(ids) * 4} labels, {len(df)} regions >= {args.min_nm2:.0f} nm^2 "
          f"({per_label.reindex(pd.MultiIndex.from_product([ids, F.SLOTS]), fill_value=0).median():.0f} per label, "
          f"median), {time.time() - t:.0f} s -> {paths.results('errormaps')}")
    print(df.groupby("check").area_nm2.agg(["size", "median", "max"]).round(0).to_string())


if __name__ == "__main__":
    main()
