"""Error map and region list of every cryo-ET and placenta prediction (T035), from `hack.features.errormaps_3d`.

For each prediction, each check gives a bool map (see that module for the checks and their rules). This script writes:
- the error map (CONTRACTS.md): `$RESULTS_DIR/<user>/errormaps/<volume>_pred_<id>.tif`, float32, same shape as the
  prediction, the number of checks that flag each voxel (0 = confident). zlib-compressed, since most voxels are 0;
- the region list: `$RESULTS_DIR/<user>/errormaps_3d/<dataset>_regions.parquet` and `.csv`, one row per connected
  region (26-connected) of one check, with its size in voxels, centre and bounding box, ranked by size within each
  prediction. Regions under `--min-voxels` are left out of the list (not of the map);
- a summary: `errormaps_3d/<dataset>_summary.parquet`, one row per prediction: label voxels and flagged voxels per check.

Each volume is read once (memory-mapped) with its derived arrays; its predictions are read one at a time, each with its
own image only. No ground truth, no key, no other prediction. Cryo-ET uses the ring candidates cached by
scripts/cryoet_features.py (`global_score/rings/<volume>.csv`), and makes the cache if it is missing.

Usage:
    uv run python scripts/errormaps_3d.py [--dataset all] [--jobs 8] [--limit 2]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed
from scipy import ndimage as ndi

from hack.common import paths
from hack.common.roi import ROI, list_rois, load_roi
from hack.features import errormaps_3d as E

MIN_VOXELS = {"cryoet": 20, "placenta": 50}  # smallest region kept in the list
REGION_COLUMNS = ["volume", "pred_id", "check", "voxels", "z", "y", "x", "z0", "y0", "x0", "z1", "y1", "x1"]
FULL = np.ones((3, 3, 3), bool)


def candidates(volume: str, image: np.ndarray, workers: int = 2) -> pd.DataFrame:
    """Ring candidates of one tomogram, from the cache shared with scripts/cryoet_features.py."""
    cache = paths.results("global_score", "rings", f"{volume}.csv")
    if not cache.exists():
        from hack.features.cryoet_wall import find_candidates, normalise
        find_candidates(normalise(np.asarray(image, np.float32)), workers=workers).to_csv(cache, index=False)
    return pd.read_csv(cache)


def prepare(dataset: str, roi: ROI) -> dict:
    image = np.asarray(roi.image(), dtype=np.float32)
    return E.prepare(dataset, image, candidates(roi.volume, image) if dataset == "cryoet" else None)


def regions(flags: dict[str, np.ndarray], volume: str, pid: int, min_voxels: int) -> pd.DataFrame:
    """Connected regions of each check, `min_voxels` or larger."""
    parts = []
    for check, f in flags.items():
        lab, n = ndi.label(f, FULL)
        if n == 0:
            continue
        where = np.nonzero(lab)
        ids = lab[where]
        size = np.bincount(ids, minlength=n + 1)[1:]
        centre = [np.bincount(ids, w, minlength=n + 1)[1:] / size for w in where]
        boxes = ndi.find_objects(lab)
        df = pd.DataFrame({"volume": volume, "pred_id": pid, "check": check, "voxels": size,
                           "z": centre[0], "y": centre[1], "x": centre[2]})
        for a, name in enumerate("zyx"):
            df[f"{name}0"] = [b[a].start for b in boxes]
            df[f"{name}1"] = [b[a].stop for b in boxes]
        parts.append(df[df["voxels"] >= min_voxels])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=REGION_COLUMNS)


def map_name(volume: str, pid: int) -> str:
    return f"{volume}_pred_{pid:03d}.tif"


def run(dataset: str, volume: str, out_dir: Path | None = None, pids: list[int] | None = None,
        min_voxels: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the maps of the predictions of one volume (all, or `pids`) to `out_dir` (default
    `$RESULTS_DIR/<user>/errormaps`) and return (regions, summary)."""
    t = time.time()
    roi = load_roi(dataset, volume)
    prep = prepare(dataset, roi)
    out_dir = out_dir or paths.results("errormaps")
    min_voxels = MIN_VOXELS[dataset] if min_voxels is None else min_voxels
    reg, summary = [], []
    for pid in pids or roi.pred_ids:
        mask = roi.prediction(pid)
        flags = E.maps(dataset, prep, mask)
        emap = E.count(flags)
        tifffile.imwrite(out_dir / map_name(volume, pid), emap, compression="zlib")
        reg.append(regions(flags, volume, pid, min_voxels))
        summary.append({"dataset": dataset, "volume": volume, "pred_id": pid, "label_voxels": int(mask.sum()),
                        "flagged": int((emap > 0).sum())} | {c: int(f.sum()) for c, f in flags.items()})
        del mask, flags, emap
    print(f"{dataset} {volume}: {len(summary)} maps, {time.time() - t:.0f} s", flush=True)
    return pd.concat(reg, ignore_index=True), pd.DataFrame(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["cryoet", "placenta", "all"], default="all")
    ap.add_argument("--jobs", type=int, default=8, help="volumes in parallel (max's runs share 24 threads)")
    ap.add_argument("--limit", type=int, default=None, help="first N volumes only, for a quick check")
    args = ap.parse_args()

    for dataset in ["cryoet", "placenta"] if args.dataset == "all" else [args.dataset]:
        vols = list_rois(dataset)[: args.limit]
        t = time.time()
        out = Parallel(n_jobs=min(args.jobs, len(vols)))(delayed(run)(dataset, v) for v in vols)
        reg = pd.concat([r for r, _ in out], ignore_index=True)
        reg = reg.sort_values(["volume", "pred_id", "voxels"], ascending=[True, True, False], ignore_index=True)
        reg["region_rank"] = reg.groupby(["volume", "pred_id"]).cumcount() + 1
        reg = reg[["volume", "pred_id", "region_rank"] + REGION_COLUMNS[2:]]
        summary = pd.concat([s for _, s in out], ignore_index=True)
        base = paths.results("errormaps_3d", f"{dataset}_regions.parquet")
        reg.to_parquet(base, index=False)
        reg.to_csv(base.with_suffix(".csv"), index=False, float_format="%.1f")
        summary.to_parquet(paths.results("errormaps_3d", f"{dataset}_summary.parquet"), index=False)

        checks = E.CHECKS[dataset]
        share = summary[checks].sum() / summary["label_voxels"].sum()
        print(f"{dataset}: {len(summary)} maps of {len(vols)} volumes, {len(reg)} regions >= {MIN_VOXELS[dataset]} "
              f"voxels, {time.time() - t:.0f} s -> {paths.results('errormaps')}")
        print("flagged voxels per check, over all label voxels:")
        print(share.round(4).to_string())
        print("regions per check:")
        print(reg.groupby("check")["voxels"].agg(["size", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
