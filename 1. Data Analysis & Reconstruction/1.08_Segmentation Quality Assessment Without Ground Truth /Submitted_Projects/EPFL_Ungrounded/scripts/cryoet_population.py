"""Typical vesicle of each tomogram and atypical predicted objects (hack.features.cryoet_population, T019).

Reads no ground truth and never pools the predictions of a tomogram. Needs the ring caches written by
`scripts/cryoet_features.py` (`results/<user>/global_score/rings/<volume>.csv`).

Writes under `results/<user>/population/`:
- `objects.parquet`: one row per predicted object (volume, pred_id, object, centre, radius, d_image, d_label, the
  z-score of each part, reason, class). Also a review list: `wrong` first, then `hard_to_see`.
- `references.parquet`: one row per tomogram (strong rings, image cut, typical wall profile).
- `population_features.parquet`: one row per prediction (`atypical_share`, `wrong_share`, `hard_share`), with the
  directions in the parquet metadata (`hack_direction`), so `scripts/evaluate.py --features` reads it.
- `population_summary.csv`: the same rows plus `n_objects` and `n_ref_rings` (context, not features).
`--volume` writes `*_subset` files instead.

Usage:
    uv run python scripts/cryoet_population.py                       # all 47 tomograms, a few minutes
    uv run python scripts/cryoet_population.py --volume CryoET001 --workers 1
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hack.common import paths
from hack.common.roi import list_rois, load_roi
from hack.features import cryoet_population as P
from hack.features.cryoet_wall import normalise


def run(volume: str) -> tuple[list[pd.DataFrame], list[dict], dict, float]:
    start = time.perf_counter()
    roi = load_roi("cryoet", volume)
    z = normalise(roi.image())
    cache = paths.results("global_score", "rings", f"{volume}.csv")
    if not cache.exists():
        raise FileNotFoundError(f"{cache} missing: run scripts/cryoet_features.py --volume {volume} first")
    ref = P.reference(z, pd.read_csv(cache))
    tables, rows = [], []
    for pid, mask in roi.predictions():
        t = P.describe(z, mask, ref)
        rows.append({"dataset": "cryoet", "volume": volume, "pred_id": pid, "n_objects": len(t),
                     "n_ref_rings": ref.n_rings} | P.prediction_features(t, ref))
        tables.append(t.assign(volume=volume, pred_id=pid))
    info = {"volume": volume, "n_ref_rings": ref.n_rings, "cut_image": ref.cut_image,
            "offset_med": ref.offset[0], "offset_mad": ref.offset[1],
            "radius_med": ref.radius[0], "radius_mad": ref.radius[1],
            "profile": None if ref.profile_med is None else ref.profile_med.tolist()}
    return tables, rows, info, time.perf_counter() - start


def write_features(df: pd.DataFrame, out) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {}) | {b"hack_direction": json.dumps(P.DIRECTION).encode()}
    pq.write_table(table.replace_schema_metadata(meta), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", action="append", help="only these tomograms (repeatable); writes *_subset files")
    ap.add_argument("--workers", type=int, default=12, help="tomograms in parallel, about 2 GB each")
    args = ap.parse_args()

    volumes = args.volume or list_rois("cryoet")
    tables, rows, infos = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(run, v): v for v in volumes}
        for n, job in enumerate(as_completed(jobs), 1):
            t, r, info, seconds = job.result()
            tables += t
            rows += r
            infos.append(info)
            note = "" if info["profile"] else "  (too few strong rings: features NaN)"
            print(f"[{n}/{len(volumes)}] {jobs[job]}: {info['n_ref_rings']} strong rings, {seconds:.0f} s{note}",
                  flush=True)

    tag = "_subset" if args.volume else ""
    out = paths.results("population")
    out.mkdir(parents=True, exist_ok=True)
    keys = ["volume", "pred_id", "object"]
    objects = pd.concat(tables, ignore_index=True)
    objects = objects[keys + [c for c in objects.columns if c not in keys]].sort_values(keys)
    objects.to_parquet(out / f"objects{tag}.parquet", index=False)
    pd.DataFrame(infos).sort_values("volume").to_parquet(out / f"references{tag}.parquet", index=False)
    summary = pd.DataFrame(rows).sort_values(["volume", "pred_id"])
    summary.to_csv(out / f"population_summary{tag}.csv", index=False)
    write_features(summary[["dataset", "volume", "pred_id"] + P.FEATURES], out / f"population_features{tag}.parquet")

    counts = objects["class"].value_counts().to_dict()
    print(f"{len(objects)} objects in {len(summary)} predictions: {counts}")
    print(summary[P.FEATURES].describe().round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
