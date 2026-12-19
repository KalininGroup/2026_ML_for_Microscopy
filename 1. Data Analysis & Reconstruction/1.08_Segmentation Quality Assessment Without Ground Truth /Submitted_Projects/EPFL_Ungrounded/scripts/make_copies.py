"""Training copies for the combiner (T013): one row of features per (image, label) copy, without the ground truth.

Every copy starts from a prediction we have (never from the GT, never from key.csv) and is one of:
| copy_kind         | what changes                                                   | target |
|-------------------|----------------------------------------------------------------|--------|
| `original`        | nothing                                                        | 1      |
| `image_nuisance`  | the image only (noise, blur, gamma, drift); label still right  | 1      |
| `label_damage`    | the label (`hack.common.damage.KINDS[dataset]`), mostly mild    | 0      |
| `misregistration` | the label shifted or rotated against the image                 | 0      |
| `wrong_image`     | an original label of another volume (FIB-SEM: another look-alike group, same pixel size if possible) | 0 |
| `exam`            | an exam damage (`EXAM_KINDS[dataset]`), only with `--exam`, never in the training table | 0 |

Image versions (v2, T031): each unit has its original image and `n_image` varied images. The good copies are every
prediction on every version (`original` on the original, `image_nuisance` on the others); each damaged, misregistered
or wrong-image copy is scored on a version drawn uniformly from the same list. Good and bad copies so see the same
mix of image changes, and an image change says nothing about the target (in v1 every varied image had target 1, and
blurred copies scored above their originals). `image_id` (`o`, `i0`, ...) and `image_change` (`none`, `blur`, ...)
say which version a copy was scored on.

The unit of work is one volume (FIB-SEM: one image). Image-side intermediates (cryo-ET ring candidates, placenta
texture and gradient, FIB-SEM gradient) are computed once per image version, one version at a time. Each damaged copy
has its own seed, so it does not depend on the order of the work. Each unit writes one shard; a shard that exists is
not redone, so a run can be stopped and resumed. The shards are joined at the end into
`$RESULTS_DIR/<user>/training/<dataset>_copies_<version>.parquet` (shards in `<dataset>_shards_<version>/`; the v1
tables of T015 are `<dataset>_copies.parquet`), or with `--exam` into `<dataset>_exam.parquet` (originals and exam
copies, on the original image only):
- id columns: dataset, volume, group, pred_id (str; wrong_image: "<source volume>/<source pred_id>"), copy_id,
  copy_kind, damage, level, target, image_id, image_change;
- quality features, higher is better, NaN where they do not apply;
- context columns, `ctx_...`.

Features: FIB-SEM `fibsem_features.features` (with the T029 crack features and the image context); cryo-ET
`cryoet_wall.wall_features` and three T027 object features (`oversized_share`, `fit_fail_share`, `missed_ring_mass`);
placenta `edge` (texture ratio as context). Both 3D datasets also get the T009 structure features, sign-flipped so
higher is better (size-like ones as context, and placenta `frag_share`, which rises when a mask grows). Placenta uses
every 8th slice, as `placenta_features.py`.

Usage:
    uv run python scripts/make_copies.py --dataset placenta --time            # seconds per copy, writes nothing
    uv run python scripts/make_copies.py --dataset placenta --jobs 6 --n-label 8 --n-image 2
    uv run python scripts/make_copies.py --dataset cryoet --jobs 3 --limit 2   # first 2 units only
    uv run python scripts/make_copies.py --dataset placenta --jobs 12 --exam   # exam damages only
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed

from hack.common import paths
from hack.common.damage import EXAM_KINDS, KINDS, damage, draw, misregister, vary_image
from hack.common.io import read_tiff
from hack.common.roi import list_rois, load_roi
from hack.features.structure import DIRECTION, structure_features

STEP = 8  # placenta: every 8th slice, as scripts/placenta_features.py
SMALL = {"cryoet": 500, "placenta": 1000 // STEP}  # fragment size, voxels (placenta: in the slices used)
_SIZE_CTX = {"fg_fraction", "n_objects", "largest_share", "obj_size_cv"}
STRUCT_CTX = {"cryoet": _SIZE_CTX, "placenta": _SIZE_CTX | {"frag_share"}}  # placenta frag_share rises under dilate
IDS = ["dataset", "volume", "group", "pred_id", "copy_id", "copy_kind", "damage", "level", "target",
       "image_id", "image_change"]
TARGET = {"original": 1, "image_nuisance": 1, "label_damage": 0, "misregistration": 0, "wrong_image": 0, "exam": 0}


def _seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


def _iqr(image: np.ndarray) -> float:
    sample = np.asarray(image).ravel()[:: max(image.size // 2_000_000, 1)]
    q1, q3 = np.percentile(sample, [25, 75])
    return float(q3 - q1)


def _structure(mask: np.ndarray, dataset: str) -> dict[str, float]:
    out = {}
    for name, v in structure_features(mask, SMALL[dataset]).items():
        if name in STRUCT_CTX[dataset]:
            out[f"ctx_{name}"] = float(v)
        else:
            out[name] = float(v) if DIRECTION[name] > 0 else 0.0 - float(v)
    return out


def _fit(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Crop or pad (with background) a 3D mask along z, centred, to `shape`."""
    out = np.zeros(shape, bool)
    nz, tz = mask.shape[0], shape[0]
    s, d = max((nz - tz) // 2, 0), max((tz - nz) // 2, 0)
    n = min(nz, tz)
    out[d:d + n] = mask[s:s + n, :shape[1], :shape[2]]
    return out


# ---------- one adapter per dataset: image, predictions, image-side preparation, features ----------

class Placenta:
    name = "placenta"

    def units(self) -> list[str]:
        return list_rois("placenta")

    def group(self, unit: str) -> str:
        return unit

    def load(self, unit: str):
        roi = load_roi("placenta", unit)
        image = np.array(roi.image()[::STEP], dtype=np.float32)
        dup = {p for g in roi.duplicates() for p in g[1:]}
        preds = {str(pid): np.array(read_tiff(path)[::STEP]) > 0 for pid, path in roi.pred_paths.items()
                 if pid not in dup}
        return image, preds, None

    def other_label(self, unit: str, shape, rng):
        others = [u for u in self.units() if u != unit]
        src = others[rng.integers(len(others))]
        roi = load_roi("placenta", src)
        pid = roi.pred_ids[rng.integers(len(roi.pred_ids))]
        return f"{src}/{pid}", _fit(np.array(read_tiff(roi.pred_paths[pid])[::STEP]) > 0, shape)

    def prepare(self, image, meta, original: bool):
        from hack.features.placenta_image import gradient, texture
        return {"tex": texture(image), "grad": gradient(image), "ctx_image_contrast": _iqr(image)}

    def features(self, prep, mask, meta):
        from hack.features.placenta_image import edge_score, texture_ratio
        return ({"edge": edge_score(prep["grad"], mask)} | _structure(mask, self.name)
                | {"ctx_texture_ratio": texture_ratio(prep["tex"], mask), "ctx_image_contrast": prep["ctx_image_contrast"]})


class CryoET:
    name = "cryoet"

    def __init__(self, fft_workers: int = 2):
        self.fft_workers = fft_workers

    def units(self) -> list[str]:
        return list_rois("cryoet")

    def group(self, unit: str) -> str:
        return unit

    def load(self, unit: str):
        roi = load_roi("cryoet", unit)
        image = np.array(roi.image(), dtype=np.float32)
        dup = {p for g in roi.duplicates() for p in g[1:]}
        preds = {str(pid): roi.prediction(pid) for pid in roi.pred_ids if pid not in dup}
        return image, preds, {"unit": unit}

    def other_label(self, unit: str, shape, rng):
        others = [u for u in self.units() if u != unit]
        src = others[rng.integers(len(others))]
        roi = load_roi("cryoet", src)
        pid = roi.pred_ids[rng.integers(len(roi.pred_ids))]
        return f"{src}/{pid}", _fit(roi.prediction(pid), shape)

    def prepare(self, image, meta, original: bool):
        from hack.features.cryoet_wall import find_candidates, normalise
        z = normalise(image)
        if original:  # shared with scripts/cryoet_features.py
            cache = paths.results("global_score", "rings", f"{meta['unit']}.csv")
            if not cache.exists():
                find_candidates(z, workers=self.fft_workers).to_csv(cache, index=False)
            candidates = pd.read_csv(cache)
        else:
            candidates = find_candidates(z, workers=self.fft_workers)
        return {"z": z, "candidates": candidates, "ctx_image_contrast": _iqr(image)}

    def features(self, prep, mask, meta):
        from hack.features.cryoet_objects import object_features
        from hack.features.cryoet_wall import FEATURES, ring_features, vesicle_recall
        try:
            ring = ring_features(prep["z"], mask)
        except ValueError:  # _thickness: wall profile with its minimum at an end (seen on a damaged label)
            ring = dict.fromkeys(FEATURES[:3], np.nan)
        # T027: missed_ring_strength left out (fails its damage test, rho 0.95 with the mass)
        obj = object_features(mask, prep["candidates"])
        obj = {k: obj[k] for k in ("oversized_share", "fit_fail_share", "missed_ring_mass")}
        return (ring | {"vesicle_recall": vesicle_recall(mask, prep["candidates"])} | obj | _structure(mask, self.name)
                | {"ctx_image_contrast": prep["ctx_image_contrast"]})


class Fibsem:
    name = "fibsem"

    def __init__(self):
        from hack.features.fibsem_groups import lookalike_groups
        self.groups = lookalike_groups()
        self._pixel = None

    def units(self) -> list[str]:
        return list(self.groups.index)

    def group(self, unit: str) -> str:
        return self.groups[unit]

    def pixel_nm(self) -> pd.Series:
        """Pixel size of every image, from the TIFF description only (no pixels read)."""
        if self._pixel is None:
            from hack.features import fibsem as F
            px = {}
            for i in self.units():
                with tifffile.TiffFile(paths.fibsem_path(F._table().at[i, "image"])) as tf:
                    px[i] = round(json.loads(tf.pages[0].description)["pixel_size"]["x"] * 1e9, 1)
            self._pixel = pd.Series(px)
        return self._pixel

    def load(self, unit: str):
        from hack.features import fibsem as F
        im = F.load_fibsem(unit)
        return im.image, dict(im.labels), {"pixel_nm": im.pixel_nm, "bit_depth": im.bit_depth}

    def other_label(self, unit: str, shape, rng):
        """An original label of an image from another look-alike group, of the same pixel size when there is one."""
        from hack.features import fibsem as F
        px = self.pixel_nm()
        other = self.groups[self.groups != self.groups[unit]].index
        same = [i for i in other if px[i] == px[unit]]
        pool = same or list(other)
        src = pool[rng.integers(len(pool))]
        slot = F.SLOTS[rng.integers(4)]
        lab = F.read_label(src, slot)
        if lab.shape != shape:
            return None, None
        return f"{src}/{slot}", lab

    def prepare(self, image, meta, original: bool):
        from hack.features import fibsem as F
        from hack.features import fibsem_checks as C
        from hack.features.fibsem_features import image_context
        if not original:  # the pipeline normalises every image it loads
            image = F.normalise(image)
        return {"image": image, "grad": C.gradient(image, meta["pixel_nm"]),
                "ctx": image_context(image, meta["pixel_nm"]) | {"ctx_bit_depth": float(meta["bit_depth"])}}

    def features(self, prep, label, meta):
        from hack.features.fibsem_features import features
        return features(prep["image"], label, meta["pixel_nm"], prep["grad"], prep["ctx"])


ADAPTERS = {"placenta": Placenta, "cryoet": CryoET, "fibsem": Fibsem}


# ---------- one unit ----------

def run_unit(ad, unit: str, n_label: int, n_misreg: int, n_image: int, n_wrong: int,
             timing: bool = False) -> tuple[pd.DataFrame, list[tuple[str, float]]]:
    """All copies of one volume or image. With `timing`: one prediction, every damage and misregistration kind once
    (mild, on the original image), one varied image, one wrong image."""
    rng = np.random.default_rng(_seed(ad.name, unit))
    image, preds, meta = ad.load(unit)
    kinds = KINDS[ad.name]
    px = meta.get("pixel_nm") if meta else None
    if timing:
        preds = dict(list(preds.items())[:1])
    rows, times = [], []
    base = {"dataset": ad.name, "volume": unit, "group": ad.group(unit)}

    def add(prep, version, pred_id, copy_id, copy_kind, kind, level, label, t0):
        f = ad.features(prep, label, meta)
        times.append((copy_kind, time.perf_counter() - t0))
        rows.append(base | {"pred_id": pred_id, "copy_id": copy_id, "copy_kind": copy_kind, "damage": kind,
                            "level": float(level), "target": TARGET[copy_kind], "image_id": version[0],
                            "image_change": version[1]} | f)

    # The plan, drawn from the unit's rng before any work: the image versions, then for every copy its damage and
    # the version it is scored on (uniform over all versions, as the good copies are).
    versions = [("o", "none", 0.0)] + [(f"i{j}", *draw(kinds["image_nuisance"], rng)[:2])
                                       for j in range(1 if timing else n_image)]
    on = (lambda: 0) if timing else (lambda: int(rng.integers(len(versions))))
    plan = defaultdict(list)  # version index -> [(pred_id, copy_id, copy_kind, kind, level)]
    for pid in preds:
        for ck, tag, n in [("label_damage", "d", n_label), ("misregistration", "m", n_misreg)]:
            draws = ([(k, v[0]) for k, v in kinds[ck].items()] if timing
                     else [draw(kinds[ck], rng)[:2] for _ in range(n)])
            for j, (kind, level) in enumerate(draws):
                plan[on()].append((pid, f"{pid}:{tag}{j}", ck, kind, level))
    for j in range(1 if timing else n_wrong):
        plan[on()].append((None, f"w{j}", "wrong_image", "other_volume", 0))

    for v, version in enumerate(versions):
        t0 = time.perf_counter()
        if v == 0:
            prep = ad.prepare(image, meta, original=True)
        else:
            varied = vary_image(image, version[1], version[2], np.random.default_rng(_seed(ad.name, unit, version[0])))
            prep = ad.prepare(varied, meta, original=False)
            del varied
        times.append(("prepare" if v == 0 else "prepare_varied", time.perf_counter() - t0))
        for pid, label in preds.items():
            t0 = time.perf_counter()
            if v == 0:
                add(prep, version, pid, f"{pid}:o", "original", "none", 0, label, t0)
            else:
                add(prep, version, pid, f"{pid}:{version[0]}", "image_nuisance", version[1], version[2], label, t0)
        for pid, copy_id, copy_kind, kind, level in plan[v]:
            t0 = time.perf_counter()
            r = np.random.default_rng(_seed(ad.name, unit, copy_id))
            if copy_kind == "label_damage":
                bad = damage(preds[pid], kind, level, r, pixel_nm=px)
                if np.array_equal(bad, preds[pid]):  # could not be placed (e.g. no crack to delete): not a copy
                    continue
            elif copy_kind == "misregistration":
                bad = misregister(preds[pid], kind, level, r, pixel_nm=px)
            else:
                pid, bad = ad.other_label(unit, image.shape, r)
                if bad is None:
                    continue
                copy_id = f"{copy_id}:{pid}"
            add(prep, version, pid, copy_id, copy_kind, kind, level, bad, t0)
        del prep
    return pd.DataFrame(rows), times


def run_exam(ad, unit: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Every prediction of one unit on its original image: the original, and one copy per exam damage and level
    (`EXAM_KINDS`; a kind with one level once). Returns the rows and, per kind, the copies skipped as unchanged."""
    image, preds, meta = ad.load(unit)
    px = meta.get("pixel_nm") if meta else None
    prep = ad.prepare(image, meta, original=True)
    del image
    base = {"dataset": ad.name, "volume": unit, "group": ad.group(unit), "image_id": "o", "image_change": "none"}
    rows, skipped = [], defaultdict(int)
    for pid, label in preds.items():
        rows.append(base | {"pred_id": pid, "copy_id": f"{pid}:o", "copy_kind": "original", "damage": "none",
                            "level": 0.0, "target": 1} | ad.features(prep, label, meta))
        for kind, levels in EXAM_KINDS[ad.name].items():
            for j, level in enumerate(dict.fromkeys(levels)):
                copy_id = f"{pid}:x{j}:{kind}"
                bad = damage(label, kind, level, np.random.default_rng(_seed(ad.name, unit, copy_id)), pixel_nm=px)
                if np.array_equal(bad, label):
                    skipped[kind] += 1
                    continue
                rows.append(base | {"pred_id": pid, "copy_id": copy_id, "copy_kind": "exam", "damage": kind,
                                    "level": float(level), "target": 0} | ad.features(prep, bad, meta))
    return pd.DataFrame(rows), dict(skipped)


def _table(args) -> str:
    return "exam" if args.exam else f"copies_{args.version}"


def _shard_dir(dataset: str, table: str) -> Path:
    return paths.results("training", f"{dataset}_exam_shards" if table == "exam"
                         else f"{dataset}_shards_{table.removeprefix('copies_')}")


def _shard(dataset: str, table: str, unit: str) -> Path:
    return _shard_dir(dataset, table) / f"{unit}.parquet"


def do_unit(dataset: str, unit: str, args) -> tuple[str, int, float, dict]:
    ad = ADAPTERS[dataset]() if dataset != "cryoet" else CryoET(args.fft_workers)
    t = time.perf_counter()
    if args.exam:
        df, skipped = run_exam(ad, unit)
    else:
        (df, _), skipped = run_unit(ad, unit, args.n_label, args.n_misreg, args.n_image, args.n_wrong), {}
    out = _shard(dataset, _table(args), unit)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    if skipped:
        (out.with_suffix(".skipped.json")).write_text(json.dumps(skipped))
    return unit, len(df), time.perf_counter() - t, skipped


def join(dataset: str, table: str, units: list[str]) -> Path:
    parts = [pd.read_parquet(_shard(dataset, table, u)) for u in units if _shard(dataset, table, u).exists()]
    df = pd.concat(parts, ignore_index=True)
    df["pred_id"] = df["pred_id"].astype(str)
    if dataset != "fibsem":
        # Byte-identical predictions got no copies, but each still needs its original row (T013 scores them):
        # the features of the first file of its group.
        extra = []
        for u in df["volume"].unique():
            for grp in load_roi(dataset, u).duplicates():
                first = df[(df.volume == u) & (df.pred_id == str(grp[0])) & (df.copy_kind == "original")]
                for pid in grp[1:]:
                    extra.append(first.assign(pred_id=str(pid), copy_id=f"{pid}:o"))
        if extra:
            df = pd.concat([df] + extra, ignore_index=True)
            print(f"{len(extra)} duplicate predictions added as originals")
    ctx = sorted(c for c in df.columns if c.startswith("ctx_"))
    quality = [c for c in df.columns if c not in IDS and not c.startswith("ctx_")]
    df = df[IDS + quality + ctx].sort_values(["volume", "pred_id", "copy_id"], ignore_index=True)
    out = paths.results("training", f"{dataset}_{table}.parquet")
    df.to_parquet(out, index=False)
    print(f"{len(df)} copies of {df['volume'].nunique()} units, {len(quality)} quality features, {len(ctx)} context "
          f"columns -> {out}")
    print(df.groupby(["copy_kind", "target"]).size().to_string())
    if table == "exam":
        skipped = defaultdict(int)
        for f in _shard_dir(dataset, table).glob("*.skipped.json"):
            for k, n in json.loads(f.read_text()).items():
                skipped[k] += n
        print("exam copies per kind:", df[df.copy_kind == "exam"].damage.value_counts().to_dict(),
              "| skipped as unchanged:", dict(skipped) or "none")
    else:
        print("image mix (share of each target's rows per image change):")
        print(pd.crosstab(df.image_change, df.target, normalize="columns").round(3).to_string())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--time", action="store_true", help="time one copy of each kind on --limit units (default 1)")
    ap.add_argument("--exam", action="store_true", help="exam damages only (EXAM_KINDS) -> <dataset>_exam.parquet")
    ap.add_argument("--version", default="v2", help="training table <dataset>_copies_<version>.parquet")
    ap.add_argument("--n-label", type=int, default=8, help="label damages per prediction")
    ap.add_argument("--n-misreg", type=int, default=2, help="misregistrations per prediction")
    ap.add_argument("--n-image", type=int, default=2, help="varied images per unit (each scored with every prediction)")
    ap.add_argument("--n-wrong", type=int, default=4, help="labels from another volume per unit")
    ap.add_argument("--jobs", type=int, default=6, help="units in parallel")
    ap.add_argument("--fft-workers", type=int, default=2, help="cryo-ET: threads of each ring search")
    ap.add_argument("--limit", type=int, default=None, help="first N units only")
    ap.add_argument("--unit", action="append", help="only these units (repeatable)")
    args = ap.parse_args()

    ad = ADAPTERS[args.dataset]() if args.dataset != "cryoet" else CryoET(args.fft_workers)
    units = args.unit or ad.units()[: args.limit or (1 if args.time else None)]

    if args.time:
        per = defaultdict(list)
        for u in units:
            df, times = run_unit(ad, u, 0, 0, 0, 0, timing=True)
            for k, s in times:
                per[k].append(s)
            n = len(load_roi(args.dataset, u).pred_ids) if args.dataset != "fibsem" else 4
            print(f"{u}: {n} predictions, {len(df)} copies timed")
            print(f"  columns: {[c for c in df.columns if c not in IDS]}")
        print("seconds per copy (prepare: per image or varied image)")
        for k, s in per.items():
            print(f"  {k:16s} n={len(s):3d}  mean {np.mean(s):7.2f}  max {np.max(s):7.2f}")
        return

    # A resume must use the same design as the shards already written, or the table would mix two designs
    table = _table(args)
    config = {"exam": EXAM_KINDS[args.dataset]} if args.exam else {
        k: getattr(args, k) for k in ["n_label", "n_misreg", "n_image", "n_wrong"]}
    config = json.loads(json.dumps(config))  # tuples as lists, as read back
    _shard_dir(args.dataset, table).mkdir(parents=True, exist_ok=True)
    cfile = _shard_dir(args.dataset, table) / "config.json"
    if cfile.exists() and json.loads(cfile.read_text()) != config:
        raise SystemExit(f"{cfile} holds {cfile.read_text()}, this run asks for {config}: delete the shards or match it")
    cfile.write_text(json.dumps(config))
    todo = [u for u in units if not _shard(args.dataset, table, u).exists()]
    print(f"{args.dataset} {table}: {len(units)} units, {len(units) - len(todo)} done already, {len(todo)} to do",
          flush=True)
    t = time.perf_counter()
    for unit, n, s, skipped in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(do_unit)(args.dataset, u, args) for u in todo):
        extra = f", skipped {skipped}" if skipped else ""
        print(f"  {unit}: {n} copies, {s:.0f} s (elapsed {time.perf_counter() - t:.0f} s){extra}", flush=True)
    join(args.dataset, table, units)


if __name__ == "__main__":
    main()
