"""Copy check of the review order, level 2 (T037): do damaged spots come out near the top of the region list?

For each volume or image, the prediction the review list opens (rank 1 by the review's main method,
`hack.features.review.REVIEW_METHODS`, in the backup submission's `1_assessment/<dataset>_scores.parquet`) gets `--n`
seeded label damages, drawn as `make_copies.py` draws them (`damage.draw` over `KINDS[dataset]["label_damage"]`, mild
75 % of the time). On each damaged copy the error-map checks run and every connected region of each check is kept:
- FIB-SEM: checks 1-7 as `fibsem_errormaps.py`, regions of at least `MIN_NM2`;
- cryo-ET and placenta: the T035 checks as `errormaps_3d.py` (26-connected regions of at least `MIN_VOXELS`), with
  the same placenta crop size (96 slices, centred here on the label rather than the volume) and ring candidates as
  `errormaps_3d_damage_test.py`. T019's population objects are not remade on copies, so they are not in this test.

3D copies are damaged inside one box only (`BOX`, centred on a random label voxel; the label outside is unchanged).
Changed after a trial run of 4 copies per dataset (seed 99, not a result): every 3D damage kind (erode, miss, add,
speckle, dilate) spreads over the whole volume, so nearly every region touched it and random order already hit 100 %.
FIB-SEM damages are local by construction and are left as they were.

A region "hits" when it overlaps the damaged spot: original != copy, widened by `TOL` (FIB-SEM 2 px; cryo-ET 2,
placenta 3 voxels, as T035). Per copy, the regions are ordered by the review rule (`review.order_regions`: check group,
then largest first) and, as baselines, by size alone and at random. Reported: share of copies with a hit at rank 1,
in the first 3, and in the first 10 % of the list (at least one region); random order as its expected value; and the
median size of the first hitting region under the review order (a huge region that hits says little about where).

Rule, written before the first run (FIB-SEM, then the same for 3D): PASS when the first-10 % hit share of the review
order is at least twice that of random order, over all copies of a dataset. Each damage kind is reported too, passing
or not. Look-alike FIB-SEM images are not independent, so the shares come with a 95 % interval from resampling
look-alike groups (3D: resampling volumes).

Each copy is read with its own image only; no other prediction, no ground truth and no `key.csv` are read.

Usage:
    uv run python scripts/review_damage_test.py --dataset fibsem [--n 4] [--jobs 8] [--limit 5] [--seed 0]
    uv run python scripts/review_damage_test.py --dataset cryoet [--n 8]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))  # T035's scripts, for the same crop and candidates
import errormaps_3d  # noqa: E402
import errormaps_3d_damage_test as T035  # noqa: E402

from hack.common import paths  # noqa: E402
from hack.common.damage import KINDS, damage, draw  # noqa: E402
from hack.common.roi import load_roi  # noqa: E402
from hack.features import errormaps_3d as E  # noqa: E402
from hack.features import fibsem as F  # noqa: E402
from hack.features import fibsem_checks as C  # noqa: E402
from hack.features import review  # noqa: E402

MIN_NM2 = 20_000.0  # FIB-SEM: smallest region listed, as scripts/fibsem_errormaps.py and scripts/deliverables.py
MIN_VOXELS = errormaps_3d.MIN_VOXELS  # 3D: as scripts/errormaps_3d.py
TOL = {"fibsem": 2, "cryoet": 2, "placenta": 3}  # px or voxels around the damaged spot that still count
N_DEFAULT = {"fibsem": 4, "cryoet": 8, "placenta": 8}  # damaged copies per volume or image
SIZE = {"fibsem": "area_nm2", "cryoet": "voxels", "placenta": "voxels"}
TOP_SHARE = 0.10
BOX = {"cryoet": (None, 96, 96), "placenta": (32, 128, 128)}  # 3D damage box (z, y, x); None = all slices


def _crop(mask: np.ndarray, n: int | None) -> slice:
    """`n` slices centred on the middle of the label along z (all slices when `n` is None or larger). T035 takes the
    central slices of the volume; here two picked placenta labels (WL006, WL007) have no voxel there."""
    if n is None or mask.shape[0] <= n:
        return slice(None)
    cum = np.cumsum(mask.sum(axis=(1, 2)))
    mid = int(np.searchsorted(cum, cum[-1] / 2))
    lo = min(max(mid - n // 2, 0), mask.shape[0] - n)
    return slice(lo, lo + n)


def _box(mask: np.ndarray, size: tuple, rng: np.random.Generator) -> tuple[slice, ...]:
    """A box of `size` (clipped to the volume) centred on a random voxel of `mask`."""
    idx = np.flatnonzero(mask)
    centre = np.unravel_index(idx[rng.integers(len(idx))], mask.shape)
    box = []
    for c, s, n in zip(centre, size, mask.shape):
        if s is None or s >= n:
            box.append(slice(None))
        else:
            lo = int(min(max(c - s // 2, 0), n - s))
            box.append(slice(lo, lo + s))
    return tuple(box)


def _regions(maps: dict[str, np.ndarray], spot: np.ndarray, structure: np.ndarray, scale: float,
             min_size: float) -> list[dict]:
    """Connected regions of each check map, `min_size` or larger (in units of `scale` per pixel), with `hit`."""
    rows = []
    for check, m in maps.items():
        lab, n = ndi.label(m > 0, structure)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:] * scale
        hit = np.bincount(lab[spot], minlength=n + 1)[1:] > 0
        rows += [{"check": check, "size": float(sizes[k]), "hit": bool(hit[k])}
                 for k in np.flatnonzero(sizes >= min_size)]
    return rows


def run_fibsem(image_id: str, slot: str, n: int, seed: int) -> list[dict]:
    im = F.load_fibsem(image_id)
    label, px = im.labels[slot], im.pixel_nm
    grad = C.gradient(im.image, px)
    cracks = C.crack_candidates(im.image, px)
    rng = np.random.default_rng([seed, zlib.crc32(image_id.encode())])
    rows = []
    for j in range(n):
        kind, level, strength = draw(KINDS["fibsem"]["label_damage"], rng)
        bad = damage(label, kind, level, rng, pixel_nm=px)
        base = {"volume": image_id, "pred": slot, "copy": j, "damage": kind, "level": level, "strength": strength}
        changed = bad != label
        if not changed.any():  # could not be placed (e.g. no crack to delete): not a damaged copy
            rows.append(base | {"damaged": 0})
            continue
        spot = ndi.binary_dilation(changed, iterations=TOL["fibsem"])
        _, maps = C.run_label_checks(bad, im.image, px)
        _, image_maps = C.run_image_checks(bad, im.image, px, grad, cracks)
        found = _regions(maps | image_maps, spot, C.EIGHT, px**2, MIN_NM2)
        base["damaged"] = int(changed.sum())
        rows += [base | r for r in found] or [base]
    return rows


def run_3d(dataset: str, volume: str, pid: int, n: int, seed: int) -> list[dict]:
    t = time.time()
    roi = load_roi(dataset, volume)
    full = roi.image()
    mask = np.asarray(roi.prediction(pid), dtype=bool)
    z = _crop(mask, T035.CROP.get(dataset))
    mask = mask[z]
    image = np.asarray(full[z], dtype=np.float32)
    prep = T035._prepare(dataset, volume, image, varied=False)
    del image
    rng = np.random.default_rng([seed, zlib.crc32(f"{dataset}/{volume}".encode())])
    rows = []
    for j in range(n):
        kind, level, strength = draw(KINDS[dataset]["label_damage"], rng)
        box = _box(mask, BOX[dataset], rng)
        copy = mask.copy()
        copy[box] = damage(mask, kind, level, rng).astype(bool)[box]
        base = {"volume": volume, "pred": pid, "copy": j, "damage": kind, "level": level, "strength": strength}
        changed = copy ^ mask
        if not changed.any():  # e.g. no vesicles to merge
            rows.append(base | {"damaged": 0})
            continue
        spot = T035.near(changed, TOL[dataset])
        found = _regions(E.maps(dataset, prep, copy), spot, errormaps_3d.FULL, 1.0, MIN_VOXELS[dataset])
        base["damaged"] = int(changed.sum())
        rows += [base | r for r in found] or [base]
        del copy, changed, spot
    print(f"{dataset} {volume}: {n} copies, {time.time() - t:.0f} s", flush=True)
    return rows


def random_hit(n: int, h: int, k: int) -> float:
    """Chance that a random order puts at least one of `h` hits among `n` regions in its first `k`."""
    if n == 0 or h == 0:
        return 0.0
    return 1.0 - math.comb(n - h, k) / math.comb(n, k)


def per_copy(regions: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One row per damaged copy: first-hit rank under each order and the hit flags."""
    key = ["volume", "copy"]
    copies = regions[key + ["pred", "damage", "level", "strength", "damaged"]].drop_duplicates(key).set_index(key)
    copies = copies[copies["damaged"] > 0]
    r = regions.dropna(subset=["check"])
    orders = {
        "review": review.order_regions(r, review.CHECK_ORDER[dataset], "size", by=key),
        "size": r.sort_values(key + ["size"], ascending=[True, True, False]).assign(
            region_rank=lambda d: d.groupby(key).cumcount() + 1),
    }
    g = r.groupby(key)
    copies["n_regions"] = g.size().reindex(copies.index).fillna(0).astype(int)
    copies["n_hits"] = g["hit"].sum().reindex(copies.index).fillna(0).astype(int)
    copies["k10"] = np.maximum(np.ceil(TOP_SHARE * copies["n_regions"]), 1).astype(int)
    for name, o in orders.items():
        hits = o[o["hit"]].sort_values("region_rank").drop_duplicates(key).set_index(key)
        first = hits["region_rank"].reindex(copies.index)
        copies[f"first_hit_{name}"] = first
        copies[f"first_hit_size_{name}"] = hits["size"].reindex(copies.index)
        copies[f"{name}_at1"] = first <= 1
        copies[f"{name}_top3"] = first <= 3
        copies[f"{name}_top10pct"] = first <= copies["k10"]
    for col, k in (("random_at1", lambda row: 1), ("random_top3", lambda row: 3),
                   ("random_top10pct", lambda row: row["k10"])):
        copies[col] = [random_hit(row["n_regions"], row["n_hits"], min(k(row), row["n_regions"]))
                       for _, row in copies.iterrows()]
    copies["any_hit"] = copies["n_hits"] > 0
    return copies.reset_index()


MEASURES = ["any_hit"] + [f"{o}_{m}" for m in ("at1", "top3", "top10pct") for o in ("review", "size", "random")]


def summarise(copies: pd.DataFrame) -> pd.DataFrame:
    def block(g):
        return g[MEASURES].astype(float).mean()
    parts = [block(copies).to_frame("all").T.assign(
        n=len(copies), median_first_hit_size=copies["first_hit_size_review"].median())]
    for col in ("damage", "strength"):
        t = copies.groupby(col)[MEASURES].mean().assign(
            n=copies.groupby(col).size(), median_first_hit_size=copies.groupby(col)["first_hit_size_review"].median())
        parts.append(t.set_axis([f"{col}={i}" for i in t.index]))
    out = pd.concat(parts)
    out["pass"] = (out["review_top10pct"] >= 2 * out["random_top10pct"]) & (out["review_top10pct"] > 0)
    return out


def group_interval(copies: pd.DataFrame, groups: pd.Series, cols: list[str], n_boot: int = 2000,
                   seed: int = 0) -> pd.DataFrame:
    """95 % interval of the mean of `cols` from resampling groups of volumes with replacement."""
    c = copies.assign(group=copies["volume"].map(groups))
    sums = c.groupby("group")[cols].sum()
    counts = c.groupby("group").size()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(sums), size=(n_boot, len(sums)))
    boot = sums.to_numpy()[idx].sum(1) / counts.to_numpy()[idx].sum(1)[:, None]
    return pd.DataFrame({"low": np.quantile(boot, 0.025, axis=0), "high": np.quantile(boot, 0.975, axis=0)},
                        index=cols)


def picks(dataset: str, scores: Path | None) -> pd.Series:
    """Prediction ranked first in each volume by the review's main method (the one the review list opens)."""
    src = scores or paths.results("submission", "backup", "1_assessment", f"{dataset}_scores.parquet")
    s = pd.read_parquet(src)
    main, _ = review.REVIEW_METHODS[dataset]
    return s[(s["method"] == main) & (s["rank"] == 1)].set_index("volume")["pred_id"].sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["fibsem", "cryoet", "placenta"], required=True)
    ap.add_argument("--n", type=int, default=None, help="damaged copies per volume (default fibsem 4, 3D 8)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N volumes or images only, for a quick check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scores", type=Path, default=None, help="scores table (default: the backup submission's)")
    args = ap.parse_args()
    ds, n = args.dataset, args.n or N_DEFAULT[args.dataset]

    pick = picks(ds, args.scores)
    if ds == "fibsem":
        pick = pick.reindex([i for i in F.image_ids() if i in pick.index])
    pick = pick.iloc[: args.limit]
    t = time.time()
    if ds == "fibsem":
        jobs = [delayed(run_fibsem)(v, p, n, args.seed) for v, p in pick.items()]
    else:
        jobs = [delayed(run_3d)(ds, v, int(p), n, args.seed) for v, p in pick.items()]
    parts = Parallel(n_jobs=min(args.jobs, len(jobs)), verbose=2)(jobs)
    regions = pd.DataFrame([r for p in parts for r in p])
    out = paths.results("review")
    out.mkdir(parents=True, exist_ok=True)
    tag = ds + ("" if args.seed == 0 else f"_seed{args.seed}")
    regions.to_parquet(out / f"damage_test_regions_{tag}.parquet", index=False)

    copies = per_copy(regions, ds)
    copies.to_csv(out / f"damage_test_{tag}.csv", index=False, float_format="%.4g")
    summary = summarise(copies)
    if ds == "fibsem":
        from hack.features.fibsem_groups import lookalike_groups
        groups = lookalike_groups()
    else:
        groups = pd.Series(pick.index, index=pick.index)
    ci = group_interval(copies, groups, ["review_top10pct", "random_top10pct", "size_top10pct"])
    summary.to_csv(out / f"damage_test_summary_{tag}.csv", float_format="%.3f")

    r = regions.dropna(subset=["check"])
    by_check = r.groupby("check").agg(regions=("hit", "size"), hit_share=("hit", "mean"),
                                      median_size=("size", "median"))
    by_check["group"] = review.check_group(by_check.index.to_series(), review.CHECK_ORDER[ds])
    by_check = by_check.sort_values(["group", "hit_share"], ascending=[True, False])
    by_check.to_csv(out / f"damage_test_by_check_{tag}.csv", float_format="%.3f")

    skipped = int((regions.drop_duplicates(["volume", "copy"])["damaged"] == 0).sum())
    pd.set_option("display.width", 250)
    print(f"{ds}: {len(copies)} damaged copies of {len(pick)} volumes ({skipped} draws left the label unchanged), "
          f"{len(r)} regions, {time.time() - t:.0f} s")
    print(summary.round(3).to_string())
    print("\n95% interval over groups of volumes:\n" + ci.round(3).to_string())
    print("\nper check:\n" + by_check.round(3).to_string())
    a = summary.loc["all"]
    print(f"\n{'PASS' if a['pass'] else 'FAIL'}: first 10% of the review order holds the damaged spot in "
          f"{a['review_top10pct']:.0%} of copies, random order {a['random_top10pct']:.0%} (size only "
          f"{a['size_top10pct']:.0%}) -> {out}")


if __name__ == "__main__":
    main()
