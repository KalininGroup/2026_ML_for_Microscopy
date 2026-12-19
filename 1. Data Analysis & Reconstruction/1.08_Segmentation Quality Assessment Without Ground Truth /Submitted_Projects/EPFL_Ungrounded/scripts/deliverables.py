"""Backup submission (T025): one command that writes the four deliverables the organisers asked for.

1. `1_assessment/`  a quality score for every prediction, without ground truth (GT), by each method;
2. `2_ranking/`     the predictions of each tomogram or ROI ranked best first, by each method (cryo-ET and
                    placenta in the organisers' CSV layout, both layouts; FIB-SEM: the four slots of each image and
                    the pick);
3. `3_quality/`     every quality feature of every prediction, warnings, and maps of likely wrong regions with a
                    list of those regions;
4. `4_review/`      the order in which an expert should look at volumes or images, with the reason, and the regions
                    to look at first in each.
Plus `models/` (the frozen combiners used, copied once), `manifest.json`, `README.md` and `POC.md`.

Two or three methods per dataset are always computed, side by side (strengths and limits in notes/max_poc.md).
The default is the one chosen by T033's selection rule on exam damages (tasks/T033-depth3.md); the review order
compares it with the second method of the list.
| dataset  | default       | other             |
|----------|---------------|-------------------|
| cryo-ET  | combiner_v2   | geomean, combiner |
| placenta | equal_rank_v2 | geomean, combiner |
| FIB-SEM  | combiner      | equal_rank        |
`geomean` is T010's equal-weight geometric mean (placenta: the edge score alone); `combiner` is T013's frozen depth-2
model trained on damaged copies of our own predictions (T015's v1 copies); `equal_rank` is the mean percentile of the
features within the originals of those copies. `combiner_v2` and `equal_rank_v2` are the same, fitted on T031's v2
copies (`combiner/<dataset>_d2_v2/`).

Every score depends on one image and one prediction only. Nothing here reads `key.csv` or a ground-truth volume.

The features are computed with the same code that made the combiners' training copies (`make_copies.py` adapters for
3D, `fibsem_features.py` for FIB-SEM). The slow stages (features, maps) are cached in the output folder and skipped
when their output covers the same volumes; `--redo` recomputes them.

Usage:
    uv run python scripts/deliverables.py --jobs 16                        # everything, ~18 min
    uv run python scripts/deliverables.py --dataset placenta --limit 2 --out SCRATCH   # quick check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the sibling scripts below (proof-of-concept shortcut)
import combine_scores  # noqa: E402
import errormaps_3d  # noqa: E402
import fibsem_errormaps  # noqa: E402
import fibsem_features as fibsem_feature_script  # noqa: E402
import global_score  # noqa: E402
import make_copies  # noqa: E402
import write_ranking_csv  # noqa: E402

from hack.common import combine, paths  # noqa: E402
from hack.common.roi import list_rois, load_roi  # noqa: E402
from hack.features import fibsem as F  # noqa: E402
from hack.features import placenta_image, review  # noqa: E402

DATASETS = ["cryoet", "placenta", "fibsem"]
METHODS = {"cryoet": ["combiner_v2", "geomean", "combiner"], "placenta": ["equal_rank_v2", "geomean", "combiner"],
           "fibsem": ["combiner", "equal_rank"]}
DEFAULT = {d: m[0] for d, m in METHODS.items()}
VOXEL = {"cryoet": (1.584, "nm"), "placenta": (0.81, "um")}  # organiser answers, docs/ORGANISER_ANSWERS.md
MIN_NM2 = 20_000.0  # FIB-SEM: smallest region listed, as scripts/fibsem_errormaps.py
MODEL_FILES = ["model.joblib", "model.json", "equal_rank.joblib"]
# methods fitted on the v2 copies (T033): their files, frozen in models/<dataset>/<method>/ from combiner/<folder>/
VARIANTS = {"combiner_v2": ("{dataset}_d2_v2", MODEL_FILES),
            "equal_rank_v2": ("{dataset}_d2_v2", ["equal_rank.joblib"])}
KEYS = ["dataset", "volume", "pred_id"]
REPO = Path(__file__).resolve().parents[1]


# ---------- 1. features (one row per prediction) ----------

def _features_3d(dataset: str, volume: str) -> pd.DataFrame:
    """Feature rows of every prediction of one ROI, as the "original" rows of make_copies.py."""
    df, _ = make_copies.run_unit(make_copies.ADAPTERS[dataset](), volume, 0, 0, 0, 0)
    df = df[[c for c in df.columns if c in KEYS or c not in make_copies.IDS]]
    extra = []  # byte-identical files were scored once; each still gets its row
    for grp in load_roi(dataset, volume).duplicates():
        first = df[df["pred_id"] == str(grp[0])]
        extra += [first.assign(pred_id=str(pid)) for pid in grp[1:]]
    return pd.concat([df] + extra, ignore_index=True).astype({"pred_id": int})


def _features_fibsem(image_id: str) -> pd.DataFrame:
    return pd.DataFrame(fibsem_feature_script.run(image_id))


def units_of(dataset: str) -> list[str]:
    return F.image_ids() if dataset == "fibsem" else list_rois(dataset)


def stage_features(dataset: str, units: list[str], out: Path, jobs: int, redo: bool,
                   need: list[str] = ()) -> pd.DataFrame:
    """`need`: columns the frozen models read; a cached table without one of them is recomputed."""
    target = out / "3_quality" / f"{dataset}_metrics.parquet"
    if target.exists() and not redo:
        cached = pd.read_parquet(target)
        lacking = [c for c in need if c not in cached]
        if set(cached["volume"]) == set(units) and not lacking:
            print(f"{dataset}: features cached ({len(cached)} predictions)")
            return cached
        if lacking:
            print(f"{dataset}: cached features lack {lacking[:5]}; recomputing")
    t = time.time()
    if dataset == "fibsem":
        parts = Parallel(n_jobs=jobs, verbose=2)(delayed(_features_fibsem)(u) for u in units)
    else:
        parts = Parallel(n_jobs=jobs, verbose=2)(delayed(_features_3d)(dataset, u) for u in units)
    df = pd.concat(parts, ignore_index=True)
    ctx = sorted(c for c in df.columns if c.startswith("ctx_"))
    df = df[KEYS + [c for c in df.columns if c not in KEYS and c not in ctx] + ctx]
    df = df.sort_values(["volume", "pred_id"], ignore_index=True)
    if dataset == "placenta":  # T004: tissue no more textured than its background; a warning, not in the score
        df["warn_texture"] = ~(df["ctx_texture_ratio"] > placenta_image.TEXTURE_WARNING)
    df.to_parquet(target, index=False)
    df.to_csv(target.with_suffix(".csv"), index=False, float_format="%.5g")
    print(f"{dataset}: features of {len(df)} predictions in {len(units)} units, {time.time() - t:.0f} s -> {target}")
    return df


# ---------- 2. scores (deliverable 1) ----------

def freeze_models(dataset: str, src_root: Path, out: Path) -> tuple[Path, dict[str, str]]:
    """Copy the frozen models of `dataset` into the output once; later runs score with that copy.
    v1: `models/<dataset>/<file>`; a v2 method (`VARIANTS`): `models/<dataset>/<method>/<file>`."""
    dst, src = out / "models" / dataset, src_root / dataset
    sources = {f: src / f for f in MODEL_FILES}
    for m, (folder, files) in VARIANTS.items():
        if m in METHODS[dataset]:
            sources |= {f"{m}/{f}": src_root / folder.format(dataset=dataset) / f for f in files}
    new = [f for f in sources if not (dst / f).exists()]
    for f in new:
        if not sources[f].exists():  # a fresh clone has no combiner/ folder: use the copy shipped in the repo
            sources[f] = REPO / "models" / dataset / f
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sources[f], dst / f)
    if new:
        print(f"{dataset}: froze {', '.join(new)} into {dst}")
    hashes = {f: _sha(dst / f) for f in sources}
    if any(s.exists() and _sha(s) != hashes[f] for f, s in sources.items()):
        print(f"note: a source of {dst} has changed since it was frozen; the frozen copy is used")
    return dst, hashes


def model_columns(dataset: str, model_dir: Path) -> list[str]:
    """Every feature column a frozen model of `dataset` reads (v1 columns renamed in v2 count as their v2 twin)."""
    cols = list(combine.load(model_dir / "model").columns)
    cols += list(joblib.load(model_dir / "equal_rank.joblib").reference)
    for m in METHODS[dataset]:
        if m == "combiner_v2":
            cols += combine.load(model_dir / m / "model").columns
        if m in VARIANTS:
            cols += list(joblib.load(model_dir / m / "equal_rank.joblib").reference)
    cols = [combine_scores.RENAMED_V2.get(c, (c,))[0] for c in cols]
    return list(dict.fromkeys(cols))


def _combined(model: combine.Combiner, eq: combine.EqualRank, rows: pd.DataFrame) -> np.ndarray:
    """Combiner score; exact ties of the shallow model are broken by the equal-rank score, as in combine_scores.py."""
    return (model.score(rows) + combine_scores.TIE_EPS * eq.score(rows)) / (1 + combine_scores.TIE_EPS)


def stage_scores(dataset: str, feats: pd.DataFrame, model_dir: Path, out: Path) -> pd.DataFrame:
    model = combine.load(model_dir / "model")
    eq = joblib.load(model_dir / "equal_rank.joblib")
    # the v1 models read some columns that T031's v2 features renamed (placenta frag_share -> ctx_frag_share)
    v1, filled = combine_scores.with_v1_columns(feats, model.columns + list(eq.reference))
    if filled:
        print(f"{dataset}: v1 models read {'; '.join(filled)}")
    models = {"combiner": (model, eq, v1), "equal_rank": (None, eq, v1)}
    for m in METHODS[dataset]:
        if m in VARIANTS:
            models[m] = (combine.load(model_dir / m / "model") if m == "combiner_v2" else None,
                         joblib.load(model_dir / m / "equal_rank.joblib"), feats)
    for m, (cm, e, rows) in models.items():  # a model column missing here would be scored as NaN, silently
        missing = [c for c in (cm.columns if cm else []) + list(e.reference) if c not in rows]
        if missing and m in METHODS[dataset]:
            raise SystemExit(f"{dataset}: {m} reads columns the feature table lacks: {missing[:5]}")
    values = {
        "geomean": lambda: global_score.geometric_mean(feats[global_score.FEATURES[dataset]]).to_numpy(),
        "combiner": lambda: _combined(model, eq, v1),
        "equal_rank": lambda: eq.score(v1),
        "combiner_v2": lambda: _combined(models["combiner_v2"][0], models["combiner_v2"][1], feats),
        "equal_rank_v2": lambda: models["equal_rank_v2"][1].score(feats),
    }
    scores = pd.concat([feats[KEYS].assign(method=m, score=values[m]()) for m in METHODS[dataset]], ignore_index=True)
    scores["rank"] = combine_scores.ranks(scores).astype(int)
    target = out / "1_assessment" / f"{dataset}_scores.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(target, index=False)
    scores.to_csv(target.with_suffix(".csv"), index=False, float_format="%.6g")
    return scores


# ---------- 3. rankings (deliverable 2) ----------

def stage_rankings(dataset: str, scores: pd.DataFrame, units: list[str], limited: bool, out: Path) -> None:
    base = out / "2_ranking"
    if dataset == "fibsem":
        for m in METHODS[dataset]:
            s = scores[scores["method"] == m].sort_values(["volume", "rank"])
            s = s.rename(columns={"volume": "image_id", "pred_id": "slot"})
            (base / m).mkdir(parents=True, exist_ok=True)
            s[["image_id", "slot", "rank", "score"]].to_csv(base / m / "fibsem_ranking.csv", index=False,
                                                           float_format="%.6g")
            s.loc[s["rank"] == 1, ["image_id", "slot", "score"]].to_csv(base / m / "fibsem_picks.csv", index=False,
                                                                        float_format="%.6g")
        return
    files = write_ranking_csv.list_predictions(dataset)
    if limited:  # a quick run covers some ROIs only; the check stays strict inside them
        files = files[files["volume"].isin(units)]
    for m in METHODS[dataset]:
        ranked = write_ranking_csv.rank_dataset(files, scores, dataset, m)
        (base / m / dataset).mkdir(parents=True, exist_ok=True)
        ranked[["file"]].to_csv(base / m / f"{dataset}_ranking.csv", index=False)
        for vol, g in ranked.groupby("volume", sort=True):
            g[["file"]].to_csv(base / m / dataset / f"{vol}_ranking.csv", index=False)


# ---------- 4. maps and regions (deliverable 3) ----------

def _sha(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def stage_maps_fibsem(units: list[str], out: Path, jobs: int, redo: bool) -> pd.DataFrame:
    """Error maps of all labels (T011 checks counted per pixel) and their suspect regions."""
    target = out / "3_quality" / "fibsem_regions.parquet"
    maps = out / "3_quality" / "maps" / "fibsem"
    if target.exists() and not redo:
        cached = pd.read_parquet(target)
        if set(cached["image_id"]) == set(units) and len(list(maps.glob("*.tif"))) == 4 * len(units):
            print(f"fibsem: maps cached ({len(units) * 4})")
            return cached
    maps.mkdir(parents=True, exist_ok=True)
    t = time.time()
    parts = Parallel(n_jobs=jobs, verbose=2)(delayed(fibsem_errormaps.run)(i, MIN_NM2, maps) for i in units)
    df = pd.concat([p for ps in parts for p in ps], ignore_index=True)
    df = df.sort_values(["image_id", "slot", "area_nm2"], ascending=[True, True, False])
    df["region_rank"] = df.groupby(["image_id", "slot"]).cumcount() + 1
    df = df[["image_id", "slot", "region_rank", "check", "area_nm2", "row", "col", "top", "left", "bottom", "right"]]
    df.to_parquet(target, index=False)
    df.to_csv(target.with_suffix(".csv"), index=False, float_format="%.1f")
    print(f"fibsem: {4 * len(units)} maps, {len(df)} regions, {time.time() - t:.0f} s -> {maps}")
    return df


def _map_3d(dataset: str, volume: str, pid: int, maps: Path) -> pd.DataFrame:
    """Error map of one prediction (T035: its checks counted per voxel, scripts/errormaps_3d.py) and its regions."""
    target = maps / errormaps_3d.map_name(volume, pid)
    cache = target.with_suffix(".regions.csv")
    if target.exists() and cache.exists():
        cached = pd.read_csv(cache)
        if "check" in cached.columns:  # a map from before T035 (small fragments only) is made again
            return cached
    df, _ = errormaps_3d.run(dataset, volume, out_dir=maps, pids=[pid])
    df.to_csv(cache, index=False, float_format="%.1f")
    return df


def stage_maps_3d(dataset: str, scores: pd.DataFrame, out: Path, jobs: int, redo: bool) -> pd.DataFrame:
    """Maps for the prediction ranked first in each ROI by the default method: the one a reviewer would open."""
    maps = out / "3_quality" / "maps" / dataset
    if redo and maps.exists():
        shutil.rmtree(maps)
    maps.mkdir(parents=True, exist_ok=True)
    top = scores[(scores["method"] == DEFAULT[dataset]) & (scores["rank"] == 1)]
    keep = {errormaps_3d.map_name(v, int(p)).split(".")[0] for v, p in zip(top["volume"], top["pred_id"])}
    for f in maps.iterdir():  # maps of a prediction that is no longer first
        if f.name.split(".")[0] not in keep:
            f.unlink()
    t = time.time()
    parts = Parallel(n_jobs=jobs, verbose=2)(
        delayed(_map_3d)(dataset, v, int(p), maps) for v, p in zip(top["volume"], top["pred_id"]))
    df = pd.concat(parts, ignore_index=True).sort_values(["volume", "voxels"], ascending=[True, False],
                                                          ignore_index=True)
    size, unit = VOXEL[dataset]
    df[f"volume_{unit}3"] = df["voxels"] * size**3
    df["region_rank"] = df.groupby("volume").cumcount() + 1
    target = out / "3_quality" / f"{dataset}_regions.csv"
    df.to_csv(target, index=False, float_format="%.6g")
    print(f"{dataset}: {len(top)} maps, {len(df)} regions, {time.time() - t:.0f} s -> {maps}")
    return df


# ---------- 5. review order (deliverable 4) ----------

def population_regions(volumes: pd.DataFrame) -> pd.DataFrame:
    """T019's cryo-ET objects of class `wrong` or `hard_to_see` on each picked prediction, as review regions
    (check `population_<class>`, `detail` = T019's reason). They point at objects only: T019's shares follow
    prediction size, so they never rank volumes. Empty when `population/objects.parquet` is missing."""
    src = paths.results("population", "objects.parquet")
    if not src.exists():
        print(f"note: {src} missing, cryo-ET review without T019 objects")
        return pd.DataFrame()
    o = pd.read_parquet(src, columns=["volume", "pred_id", "size", "z", "y", "x", "reason", "class"])
    o = o[o["class"].isin(["wrong", "hard_to_see"])].merge(
        volumes[["volume", "picked"]], left_on=["volume", "pred_id"], right_on=["volume", "picked"])
    return pd.DataFrame({"volume": o["volume"], "prediction": o["pred_id"], "check": "population_" + o["class"],
                         "voxels": o["size"], "z": o["z"], "y": o["y"], "x": o["x"], "detail": o["reason"]})


def stage_review(dataset: str, scores: pd.DataFrame, feats: pd.DataFrame, regions: pd.DataFrame | None,
                 out: Path) -> pd.DataFrame:
    """Which volume or image first, then which regions of its picked prediction (T037, `hack.features.review`).

    Writes `4_review/volumes_<dataset>.csv` (one row per volume: tier, action, reason and the signals) and
    `4_review/review_<dataset>.csv` (the expert list: one row per volume and region, in the order to look at them)."""
    main, other = METHODS[dataset][:2]  # the default and the method it is compared with (T033)
    r = review.volume_order(scores, main, other)
    if dataset == "placenta":
        warn = feats.set_index(["volume", "pred_id"])["warn_texture"]
        r["texture_warning_on_pick"] = [bool(warn.get((v, p), False)) for v, p in zip(r["volume"], r["picked"])]
    base = out / "4_review"
    base.mkdir(parents=True, exist_ok=True)
    (base / f"regions_{dataset}.csv").unlink(missing_ok=True)  # T025 layout, now inside review_<dataset>.csv

    groups = review.CHECK_ORDER.get(dataset, [])
    if regions is not None and len(regions):
        if dataset == "fibsem":
            g = regions.rename(columns={"image_id": "volume", "slot": "prediction"})
        else:
            g = regions.rename(columns={"pred_id": "prediction"})
            if dataset == "cryoet":
                g = pd.concat([g, population_regions(r)], ignore_index=True)
            size, unit = VOXEL[dataset]
            g[f"volume_{unit}3"] = g["voxels"] * size**3
        g = g.drop(columns="region_rank", errors="ignore")
    else:
        g = None
    size = "area_nm2" if dataset == "fibsem" else "voxels"
    lst = review.review_list(r, g, groups, size)
    r["n_regions"] = r["volume"].map(lst.dropna(subset=["region_rank"]).groupby("volume").size()).fillna(0).astype(int)
    if dataset == "fibsem":
        r, lst = r.rename(columns={"volume": "image_id"}), lst.rename(columns={"volume": "image_id"})
    r.to_csv(base / f"volumes_{dataset}.csv", index=False, float_format="%.4g")
    lst.to_csv(base / f"review_{dataset}.csv", index=False, float_format="%.6g")
    print(f"{dataset}: review tiers {r['tier'].value_counts().sort_index().to_dict()}, {len(lst)} rows")
    return r


# ---------- 6. manifest, README ----------

def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "branch": run("branch", "--show-current"),
            "uncommitted_changes": bool(run("status", "--porcelain"))}


README = """# Segmentation quality without ground truth: backup submission (proof of concept)

Made by `scripts/deliverables.py` (T025) at {when}, from commit {commit} on branch `{branch}`{dirty}.
Data: `{data}`. No ground truth and no FIB-SEM key were read to make anything in this folder.
What each method does, what it is good at and where it fails: `POC.md`.

## Contents, by deliverable
| deliverable | where |
|---|---|
| 1. Automated quality assessment without GT | `1_assessment/<dataset>_scores.csv`: one score per prediction and method, higher is better, with its rank in its volume (1 = best) |
| 2. Ranking of all predictions per tomogram or ROI | `2_ranking/<method>/<dataset>_ranking.csv` (one file, ROIs one after the other, best first) and `2_ranking/<method>/<dataset>/<ROI>_ranking.csv` (one file per ROI), single column `file`. FIB-SEM: `2_ranking/<method>/fibsem_ranking.csv` (the four slots of each image) and `fibsem_picks.csv` |
| 3. Quality metrics and maps of likely wrong regions | `3_quality/<dataset>_metrics.csv`: every feature of every prediction (higher is better; `ctx_` columns describe the image, they are not quality). Maps in `3_quality/maps/<dataset>/<volume>_pred_<id>.tif` (float32, same shape as the prediction, 0 = confident), with region lists `3_quality/<dataset>_regions.csv` |
| 4. Strategy for prioritising expert review | `4_review/review_<dataset>.csv`: the expert list, one row per volume or image and flagged region of its picked prediction, in the order to look at them (tier, action, reason, region, its size and place). `4_review/volumes_<dataset>.csv`: one row per volume or image with the signals behind its tier. Rule below |

## Methods (all are always written; the default is used for the review list and the 3D maps)
| dataset | predictions | default | other (the review compares the default with the first one) |
|---|---|---|---|
{methods}

## Review rule
Every score below is computed on one image and one prediction alone; no two masks are ever compared.

Which volume or image first, in three tiers:
1. **Check the label**: even the best prediction scores in the lowest fifth of the dataset, so the label itself
   probably needs fixing. Lowest best score first.
2. **Choose between two predictions**: the score cannot choose. Either the best two scores are nearly tied (the gap
   is in the smallest third of the dataset), or the two scoring methods pick different predictions. Volumes with
   both signals first, then the smallest gap. The two scores compared are scores of the same labels, not the labels
   with each other.
3. **Spot check**: the rest, lowest best score first.

`action` says what to do and `reason` gives the numbers. Inside each volume or image, look at the flagged regions of
the picked prediction, by group and then largest first. FIB-SEM groups: first the regions found from the label alone
(layer order, cracks outside the lamella, stray pieces, forbidden neighbours), then those where the label disagrees
with the nearby image (edge offset, dark slits with no crack label), and last those where a class looks unlike
itself (appearance), which often comes from the image rather than the label. Cryo-ET groups: first the object
shape (objects wider than one vesicle, slices where no circle fits, small fragments and holes), then the label
against the dark vesicle wall (label off the wall, wall left unlabelled, strong rings with no label, and T019's
objects unlike the tomogram's typical vesicle), and last T019's objects with a faint wall, which may well be right.
Placenta: small fragments and holes and boundary stretches with a weak edge together, largest first (putting the
fragments first did worse than random order on damaged copies; one weak-edge region can be a whole boundary
surface, so its size says little about where to look). Scores used: {review_methods}.

## Maps
- FIB-SEM: all labels. Each pixel counts the checks that flag it (T011: layer order, cracks outside the lamella,
  stray pieces, forbidden neighbours, class appearance, edge offset; T029: dark slits with no crack label).
- Cryo-ET and placenta: the prediction ranked first in each ROI by the default method (maps of every prediction:
  `scripts/errormaps_3d.py`). Each voxel counts the T035 checks that flag it; each region in the list names its check.
  Cryo-ET: label off the dark vesicle wall (`precision`), dark wall left unlabelled along a fitted circle
  (`completeness`), objects wider than one vesicle (`oversized`), slices where no circle fits (`fit_fail`), small
  fragments and holes (`fragment`), strong dark rings of the image with no label (`missed_ring`). Placenta: boundary
  stretches with a weak grey-level edge (`weak_edge`), small fragments and holes (`fragment`). {small} Larger
  enclosed spaces are left out: in placenta they are mostly blood spaces, in cryo-ET vesicle lumens.

## Rerun
    uv run python scripts/deliverables.py --out "{out}"
Slow stages are cached here; add `--redo` to recompute them. The combiners used are the frozen copies in `models/`.
"""


def write_readme(out: Path, manifest: dict) -> None:
    names = {"cryoet": "cryo-ET", "placenta": "placenta", "fibsem": "FIB-SEM"}
    rows = [f"| {names[d]} | {v['n_predictions']} in {v['n_volumes']} {'images' if d == 'fibsem' else 'ROIs'} | "
            f"`{METHODS[d][0]}` | {', '.join(f'`{m}`' for m in METHODS[d][1:])} |"
            for d, v in manifest["datasets"].items()]
    g = manifest["git"]
    (out / "README.md").write_text(README.format(
        when=manifest["finished"], commit=g["commit"], branch=g["branch"],
        dirty=" (with uncommitted changes)" if g["uncommitted_changes"] else "", data=paths.DATA_DIR,
        methods="\n".join(rows), review_methods=", ".join(
            f"{names[d]} `{METHODS[d][0]}` (compared with `{METHODS[d][1]}`)" for d in manifest["datasets"]),
        small="Small means under 500 voxels (cryo-ET) or 1000 (placenta).", out=out), encoding="utf-8")


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, action="append", help="default: all three")
    ap.add_argument("--out", type=Path, help="output folder (default $RESULTS_DIR/<user>/submission/backup)")
    ap.add_argument("--models", type=Path, help="where the frozen combiners are (default $RESULTS_DIR/<user>/combiner)")
    ap.add_argument("--jobs", type=int, default=12, help="volumes or images in parallel")
    ap.add_argument("--limit", type=int, help="first N volumes or images per dataset, for a quick check")
    ap.add_argument("--redo", action="store_true", help="recompute cached features and maps")
    ap.add_argument("--no-3d-maps", action="store_true", help="skip the cryo-ET and placenta maps")
    args = ap.parse_args()
    out = args.out or paths.results("submission", "backup")
    for sub in ("1_assessment", "2_ranking", "3_quality", "4_review"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    models = args.models or paths.results("combiner")

    mfile = out / "manifest.json"
    manifest = json.loads(mfile.read_text()) if mfile.exists() else {"datasets": {}}
    for dataset in args.dataset or DATASETS:
        t0, times = time.time(), {}
        units = units_of(dataset)[: args.limit]
        model_dir, hashes = freeze_models(dataset, models, out)
        feats = stage_features(dataset, units, out, args.jobs, args.redo, need=model_columns(dataset, model_dir))
        times["features"] = time.time() - t0
        scores = stage_scores(dataset, feats, model_dir, out)
        stage_rankings(dataset, scores, units, args.limit is not None, out)
        t1 = time.time()
        if dataset == "fibsem":
            regions = stage_maps_fibsem(units, out, args.jobs, args.redo)
        elif not args.no_3d_maps:
            regions = stage_maps_3d(dataset, scores, out, min(args.jobs, 8), args.redo)
        else:
            regions = None
        times["maps"] = time.time() - t1
        rev = stage_review(dataset, scores, feats, regions, out)
        times["total"] = time.time() - t0
        manifest["datasets"][dataset] = {
            "n_volumes": len(units), "n_predictions": len(feats), "limited": args.limit is not None,
            "methods": METHODS[dataset], "default": DEFAULT[dataset], "model_files_sha1": hashes,
            "picks_differ_between_methods": int(rev["methods_disagree"].sum()),
            "review_tiers": {int(k): int(v) for k, v in rev["tier"].value_counts().sort_index().items()},
            "seconds": {k: round(v) for k, v in times.items()}}
        print(f"{dataset}: done in {times['total']:.0f} s; {METHODS[dataset][0]} and {METHODS[dataset][1]} pick "
              f"differently in {int(rev['methods_disagree'].sum())} of {len(rev)}")

    manifest |= {"finished": time.strftime("%Y-%m-%d %H:%M"), "git": _git(), "data_dir": str(paths.DATA_DIR)}
    mfile.write_text(json.dumps(manifest, indent=1))
    poc = REPO / "notes" / "max_poc.md"
    if poc.exists():
        shutil.copy2(poc, out / "POC.md")
    write_readme(out, manifest)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
