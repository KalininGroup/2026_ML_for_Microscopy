"""Wall and object features of every cryo-ET prediction (hack.features.cryoet_wall, cryoet_objects). Reads no
ground truth.

Writes under `results/<user>/global_score/`:
- `cryoet_features.parquet`: one row per prediction (`dataset, volume, pred_id, size`, the four wall features and
  the four object features, all higher is better; `global_score.py` uses the wall features only),
- `rings/<volume>.csv`: strong dark rings found in the image (slow, so kept; delete to redo).

Usage:
    uv run python scripts/cryoet_features.py                       # all 47 tomograms, about 20 minutes
    uv run python scripts/cryoet_features.py --volume CryoET044 --workers 1
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from hack.common import paths
from hack.common.roi import list_rois, load_roi
from hack.features.cryoet_objects import object_features
from hack.features.cryoet_wall import find_candidates, normalise, wall_features


def run(volume: str) -> tuple[list[dict], float]:
    start = time.perf_counter()
    roi = load_roi("cryoet", volume)
    z = normalise(roi.image())
    cache = paths.results("global_score", "rings", f"{volume}.csv")
    if not cache.exists():
        find_candidates(z, workers=3).to_csv(cache, index=False)
    candidates = pd.read_csv(cache)
    rows = [{"dataset": "cryoet", "volume": volume, "pred_id": pid, "size": int(mask.sum())}
            | wall_features(z, mask, candidates) | object_features(mask, candidates)
            for pid, mask in roi.predictions()]
    return rows, time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", action="append", help="only these tomograms (repeatable); writes *_subset.parquet")
    ap.add_argument("--workers", type=int, default=12, help="tomograms in parallel, about 4 GB each")
    args = ap.parse_args()

    rows = []
    volumes = args.volume or list_rois("cryoet")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(run, v): v for v in volumes}
        for n, job in enumerate(as_completed(jobs), 1):
            r, seconds = job.result()
            rows += r
            print(f"[{n}/{len(volumes)}] {jobs[job]}: {len(r)} predictions, {seconds:.0f} s", flush=True)
    out = paths.results("global_score", f"cryoet_features{'_subset' if args.volume else ''}.parquet")
    pd.DataFrame(rows).sort_values(["volume", "pred_id"]).to_parquet(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
