"""Damage test of the 3D error maps (T035): do the maps light up where a copy of a prediction was damaged?

The rule was written in tasks/T035-3d-errormaps.md before the first run. Copies are made here, on the fly, from
original predictions (the T015 copies keep features only, not masks):
- every `KINDS[dataset]["label_damage"]` kind and every misregistration, at its mild and its strong level;
- one image nuisance per volume (`vary_image`; kinds in turn, mild and strong in turn), with the labels unchanged.

For a damaged copy: damaged voxels = original XOR copy; new flags = flagged in the copy's map and not in the
original's, dilated by `TOL` voxels; domain = voxels within `NEAR` voxels of either mask. Pooled over the copies of a
damage kind at one strength, enrichment = P(new flag | damaged) / P(new flag | undamaged, in domain); it passes at 2 or
more. For an image nuisance, the share of the domain with new flags (not dilated) must be under 1 %.

Placenta copies use the central `CROP` slices of the volume (all 512 x 512 in-plane), for time: a full placenta map
takes about 75 s. Every check reads at most a few slices along z, and the crop is the same for the original and the
copy. Cryo-ET uses the whole tomogram, and for an image nuisance it finds the ring candidates again on the varied image.

No ground truth, no key, no other prediction. Writes `$RESULTS_DIR/<user>/errormaps_3d/damage_test.parquet` (one row
per copy) and `damage_summary.csv`.

Usage:
    uv run python scripts/errormaps_3d_damage_test.py [--dataset all] [--jobs 8] [--limit 2]
"""

from __future__ import annotations

import argparse
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage as ndi

from hack.common import paths
from hack.common.damage import KINDS, damage, misregister, vary_image
from hack.common.roi import list_rois, load_roi
from hack.features import errormaps_3d as E

SAMPLE = {"cryoet": (12, 2), "placenta": (8, 2)}  # volumes, predictions per volume
TOL = {"cryoet": 2, "placenta": 3}  # new flags dilated by this, voxels
NEAR = {"cryoet": 10, "placenta": 16}  # domain: within this of either mask, voxels
CROP = {"placenta": 96}  # central z slices used (time); cryo-ET: all
SEED = 35
ENRICHMENT_PASS = 2.0
NUISANCE_PASS = 0.01
NUISANCES = [("noise", 0), ("blur", 0), ("gamma", 0), ("drift", 0), ("noise", 1), ("blur", 1), ("gamma", 1),
             ("drift", 1)]  # (kind, strong), in turn over the sampled volumes


def _seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


def near(x: np.ndarray, d: float) -> np.ndarray:
    """Voxels within `d` (Euclidean) of a True voxel of `x`. The distance is computed only in the bounding box of `x`
    widened by `d`: nothing outside it can be that close."""
    out = np.zeros(x.shape, bool)
    box = []
    for a in range(x.ndim):
        hit = np.flatnonzero(x.any(axis=tuple(j for j in range(x.ndim) if j != a)))
        if not len(hit):
            return out
        r = int(np.ceil(d))
        box.append(slice(max(hit[0] - r, 0), min(hit[-1] + r + 1, x.shape[a])))
    box = tuple(box)
    out[box] = ndi.distance_transform_edt(~x[box]) <= d
    return out


def _crop(dataset: str, n: int) -> slice:
    if dataset not in CROP or n <= CROP[dataset]:
        return slice(None)
    s = (n - CROP[dataset]) // 2
    return slice(s, s + CROP[dataset])


def _prepare(dataset: str, volume: str, image: np.ndarray, varied: bool) -> dict:
    cands = None
    if dataset == "cryoet":
        cache = paths.results("global_score", "rings", f"{volume}.csv")  # as scripts/errormaps_3d.py
        if varied or not cache.exists():
            from hack.features.cryoet_wall import find_candidates, normalise
            cands = find_candidates(normalise(image), workers=2)
        else:
            cands = pd.read_csv(cache)
    return E.prepare(dataset, image, cands)


def score_copy(mask: np.ndarray, copy: np.ndarray, orig: dict, flags: dict, dataset: str,
               near_mask: np.ndarray) -> dict:
    """Counts for one damaged copy (pooled later). `near_mask` = near(mask, NEAR), the same for every copy."""
    damaged = mask ^ copy
    new = (E.count(flags) > 0) & ~(E.count(orig) > 0)
    new_t = near(new, TOL[dataset])
    undamaged = (near_mask | near(copy & ~mask, NEAR[dataset])) & ~damaged  # = near(mask | copy) & ~damaged
    out = {"damaged": int(damaged.sum()), "caught": int((damaged & new_t).sum()),
           "undamaged": int(undamaged.sum()), "false": int((undamaged & new_t).sum())}
    for c, f in flags.items():
        out[f"caught_{c}"] = int((damaged & near(f & ~orig[c], TOL[dataset])).sum())
    return out


def unit(dataset: str, volume: str, pids: list[int], nuisance: tuple[str, int]) -> list[dict]:
    t = time.time()
    roi = load_roi(dataset, volume)
    full = roi.image()
    z = _crop(dataset, full.shape[0])
    image = np.asarray(full[z], dtype=np.float32)
    prep = _prepare(dataset, volume, image, varied=False)
    rng = np.random.default_rng(_seed(SEED, dataset, volume))
    kinds = KINDS[dataset]
    rows = []
    origs = {}
    for pid in pids:
        mask = roi.prediction(pid)[z]
        orig = E.maps(dataset, prep, mask)
        near_mask = near(mask, NEAR[dataset])
        origs[pid] = (mask, orig, near_mask)
        for group, apply in [("label_damage", damage), ("misregistration", misregister)]:
            for kind, levels in kinds[group].items():
                for strength, level in zip(["mild", "strong"], levels):
                    copy = apply(mask, kind, level, rng).astype(bool)
                    base = {"dataset": dataset, "volume": volume, "pred_id": pid, "group": group, "kind": kind,
                            "strength": strength, "level": level}
                    if not (copy ^ mask).any():  # a damage that could not be placed (e.g. no vesicles to merge)
                        rows.append(base | {"damaged": 0})
                        continue
                    rows.append(base | score_copy(mask, copy, orig, E.maps(dataset, prep, copy), dataset, near_mask))

    kind, strong = nuisance
    level = kinds["image_nuisance"][kind][strong]
    varied = vary_image(image, kind, level, rng)
    prep_v = _prepare(dataset, volume, varied, varied=True)
    del varied
    for pid, (mask, orig, domain) in origs.items():
        flags = E.maps(dataset, prep_v, mask)
        new = (E.count(flags) > 0) & ~(E.count(orig) > 0)
        rows.append({"dataset": dataset, "volume": volume, "pred_id": pid, "group": "image_nuisance", "kind": kind,
                     "strength": "strong" if strong else "mild", "level": level, "domain": int(domain.sum()),
                     "new": int((new & domain).sum())}
                    | {f"new_{c}": int((flags[c] & ~orig[c] & domain).sum()) for c in flags})
    print(f"{dataset} {volume}: {len(rows)} copies, {time.time() - t:.0f} s", flush=True)
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, group, kind, strength), g in df.groupby(["dataset", "group", "kind", "strength"], sort=False):
        row = {"dataset": ds, "group": group, "kind": kind, "strength": strength}
        if group == "image_nuisance":
            share = g["new"].sum() / g["domain"].sum()
            row |= {"copies": len(g), "new_share": share, "pass": bool(share < NUISANCE_PASS)}
        else:
            used = g[g["damaged"] > 0]
            caught = used["caught"].sum() / used["damaged"].sum() if len(used) else np.nan
            false = used["false"].sum() / used["undamaged"].sum() if len(used) else np.nan
            enrich = caught / false if false > 0 else (np.inf if caught > 0 else np.nan)
            row |= {"copies": len(used), "unchanged": int((g["damaged"] == 0).sum()), "caught": caught,
                    "false": false, "enrichment": enrich, "pass": bool(enrich >= ENRICHMENT_PASS)}
            for c in E.CHECKS[ds]:
                if len(used):
                    row[f"by_{c}"] = used[f"caught_{c}"].sum() / used["damaged"].sum()
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["cryoet", "placenta", "all"], default="all")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N sampled volumes only, for a quick check")
    args = ap.parse_args()

    t = time.time()
    tasks = []
    for dataset in ["cryoet", "placenta"] if args.dataset == "all" else [args.dataset]:
        rng = np.random.default_rng(_seed(SEED, dataset))
        n_vol, n_pred = SAMPLE[dataset]
        vols = sorted(rng.choice(list_rois(dataset), n_vol, replace=False))[: args.limit]
        for j, v in enumerate(vols):
            ids = load_roi(dataset, v).pred_ids
            pids = sorted(int(p) for p in rng.choice(ids, min(n_pred, len(ids)), replace=False))
            tasks.append((dataset, v, pids, NUISANCES[j % len(NUISANCES)]))
    rows = Parallel(n_jobs=min(args.jobs, len(tasks)))(delayed(unit)(*a) for a in tasks)
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_parquet(paths.results("errormaps_3d", "damage_test.parquet"), index=False)
    summary = summarise(df)
    summary.to_csv(paths.results("errormaps_3d", "damage_summary.csv"), index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(summary.drop(columns=[c for c in summary if c.startswith("by_")]).to_string(index=False,
                                                                                    float_format="%.3f"))
    print(f"{time.time() - t:.0f} s -> {paths.results('errormaps_3d')}")


if __name__ == "__main__":
    main()
