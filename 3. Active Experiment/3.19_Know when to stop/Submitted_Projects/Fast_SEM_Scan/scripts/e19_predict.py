"""E19: read the eight new-metal images with the four frozen model sets, behind the label guard. GPU, run once.

    .venv/Scripts/python.exe -I -u scripts/e19_predict.py --labeller NAME     # NAME: the reference labeller

Choices fixed before any image was chosen: logs/e19_choices_before_run.md. That note says no model may be run
on these images before the label files are saved and their SHA-256 written in this repository. This script
therefore refuses to load ANY image of data/e19/ unless (checked in this order, before the first image byte is
read):
  1. logs/e19_labels_sha256.txt exists and lists at least one file (scripts/e19_labels.py writes it);
  2. every file it lists exists and matches its sum (when a path is listed twice, e.g. after `write --force`,
     the latest line counts and the earlier ones are reported as superseded);
  3. each image to be read has a label PNG by the reference labeller that is listed there, its labels_meta.json
     is listed there too, marks the image done and names the SHA-256 of exactly this prepared image;
  4. the prepared PNG matches the SHA-256 in results/e19_new_metal/prepared.csv.
All eight images must pass (3), or with --allow-partial only the images that pass are read. There is no
switch that turns the guard off; tests use fabricated folders through guarded_inputs(root=...).

Models (frozen, nothing retrained): starter-only (runs/), E15 (runs_e15/), E16 (runs_e16/), E17 (runs_e17/);
three outer folds x seeds 0-2 each. Each checkpoint is checked: fold, seed and training regions as named, and
the settings of its set (E15: its extra images pass e15_extra_images.check_checkpoint_extras; E16: exactly
e16_shells.SHELL; E17: both; starter-only: neither). Inference as before (scripts/e15_evaluate.py's predict16,
imported): 8 transforms, mean sigmoid map, p > 0.5, z-score over each 1024 x 1024 crop. Each 2048 square is cut
into its four 1024 crops (top-left, top-right, bottom-left, bottom-right).
Baselines (CPU): the starter's ThresholdModel ("otsu" and "fitted"), fitted per fold on the 1024 crops of the
fold's 8 training fields (data/processed), applied with the slow BSE view's polarity and threshold ("bse_high":
the new images are long-dwell BSE), per crop as the starter does; and the training mean (mean label fraction
of the fold's 8 training fields).

No fraction is computed here: only pixel counts per crop against every saved labeller (valid = not unsure;
reference = carbide + shell; carbide only), so that scripts/e19_score.py does the scoring on a CPU.
Writes results/e19_new_metal/{predictions.csv, baselines.csv, training_mean.csv, predict_provenance.json};
refuses to overwrite predictions.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

PREPARED_REL = "results/e19_new_metal/prepared.csv"
SHA_LOG_REL = "logs/e19_labels_sha256.txt"
LABELS_REL = "data/e19/labels"
IMAGES_REL = "data/e19/prepared"
OUT_REL = "results/e19_new_metal"
SIDE, CROP = 2048, 1024
SETS = {"starter": "runs", "e15": "runs_e15", "e16": "runs_e16", "e17": "runs_e17"}
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
FOLDS = tuple(f"outer_{s}" for s in SPECIMENS)
SEEDS = (0, 1, 2)
THRESHOLD = 0.5
BASELINE_VIEW = "bse_high"
COUNT_FIELDS = ("n_px", "n_valid", "n_pred_all", "n_pred_valid", "n_ref", "n_ref_carbide", "n_inter", "n_union",
                "n_inter_c", "n_union_c")
_SHA_LINE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")


class LabelGuardError(RuntimeError):
    """Raised before any image of data/e19 is read, when the labels are not saved and hashed."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_name(name: str) -> str:  # as scripts/e19_labels.py names a labeller's folder
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    if not s:
        raise LabelGuardError("labeller name has no usable characters")
    return s


# ---------------------------------------------------------------- the guard


def read_sha_log(path: Path) -> list[dict]:
    entries, block = [], None
    for k, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            block = line[1:].strip()
            continue
        m = _SHA_LINE.match(line)
        if not m:
            raise LabelGuardError(f"{path.name} line {k} is neither a comment nor '<sha256>  <path>': {line[:80]!r}")
        entries.append({"sha256": m.group(1), "rel": m.group(2).strip(), "block": block, "line": k})
    return entries


def verify_sha_log(root: Path) -> tuple[dict, list[str]]:
    """Checks 1 and 2. Returns ({relative path: sum} of the latest lines, superseded paths)."""
    log = root / SHA_LOG_REL
    if not log.exists():
        raise LabelGuardError(f"{SHA_LOG_REL} does not exist: no model may read an E19 image before the label files "
                              "are saved and their SHA-256 written (scripts/e19_labels.py write)")
    entries = read_sha_log(log)
    if not entries:
        raise LabelGuardError(f"{SHA_LOG_REL} lists no file")
    latest, superseded = {}, []
    for e in entries:
        if e["rel"] in latest and latest[e["rel"]] != e["sha256"]:
            superseded.append(e["rel"])
        latest[e["rel"]] = e["sha256"]
    for rel, s in latest.items():
        p = root / rel
        if not p.is_file():
            raise LabelGuardError(f"listed label file {rel} does not exist")
        if sha256_file(p) != s:
            raise LabelGuardError(f"listed label file {rel} does not match its SHA-256 in {SHA_LOG_REL}")
    return latest, superseded


def read_prepared(root: Path) -> list[dict]:
    with open(root / PREPARED_REL, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise LabelGuardError(f"{PREPARED_REL} lists no image")
    return rows


def _rel(root: Path, p: Path) -> str:
    return p.resolve().relative_to(root.resolve()).as_posix()


def labeller_plan(root: Path, folder: Path, latest: dict, prepared: list[dict]) -> dict:
    """page_id -> label PNG (relative path) for the images this labeller finished, checked against the log."""
    meta_p = folder / "labels_meta.json"
    if not meta_p.is_file() or _rel(root, meta_p) not in latest:
        raise LabelGuardError(f"{folder.name}: labels_meta.json is missing or not listed in {SHA_LOG_REL}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    by_file = {m["prepared_file"]: m for m in meta.get("images", [])}
    plan = {}
    for r in prepared:
        m = by_file.get(r["prepared_file"])
        if m is None:
            continue
        lab = folder / m["label_file"]
        rel = _rel(root, lab)
        if m.get("prepared_sha256") != r["prepared_sha256"]:
            raise LabelGuardError(f"{folder.name}: labels of {r['page_id']} belong to another image (prepared SHA-256)")
        if rel not in latest or m.get("png_sha256") != latest[rel]:
            raise LabelGuardError(f"{folder.name}: {rel} is not listed in {SHA_LOG_REL} with the sum in labels_meta.json")
        if m.get("done") is not True:
            continue  # an unfinished image is not a reference
        plan[r["page_id"]] = rel
    return {"annotator": meta.get("annotator", folder.name), "images": plan}


def plan_inputs(root: Path, labeller: str | None = None, allow_partial: bool = False) -> dict:
    """Checks 1-3; reads no image. Returns the reference labeller, the images to read and every labeller's files."""
    root = Path(root)
    latest, superseded = verify_sha_log(root)
    prepared = read_prepared(root)
    base = root / LABELS_REL
    folders = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    folders = [f for f in folders if (f / "labels_meta.json").exists()]
    if not folders:
        raise LabelGuardError(f"no labeller folder with labels_meta.json under {LABELS_REL}")
    if labeller is None:
        if len(folders) != 1:
            raise LabelGuardError(f"several labellers ({[f.name for f in folders]}): name the reference with --labeller")
        ref = folders[0].name
    else:
        ref = safe_name(labeller)
        if not (base / ref).is_dir():
            raise LabelGuardError(f"no labels by {labeller!r} under {LABELS_REL}")
    plans = {f.name: labeller_plan(root, f, latest, prepared) for f in folders}
    ref_images = plans[ref]["images"]
    missing = [r["page_id"] for r in prepared if r["page_id"] not in ref_images]
    if missing and not allow_partial:
        raise LabelGuardError(f"reference labeller {ref}: no saved, hashed, finished labels for {missing}; "
                              "these images may not be read (use --allow-partial to read only the labelled ones)")
    todo = [r for r in prepared if r["page_id"] in ref_images]
    if not todo:
        raise LabelGuardError(f"reference labeller {ref} has no finished, hashed image")
    return {"reference": ref, "images": todo, "labellers": plans, "superseded": superseded, "missing": missing,
            "log_entries": len(latest)}


def _read_png_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode not in ("L", "P", "I;16", "1"):
            raise ValueError(f"{path.name}: expected a grey PNG, got mode {im.mode}")
        return np.asarray(im.convert("L") if im.mode != "L" else im).copy()


def _read_image(path: Path) -> np.ndarray:
    """The only place an E19 image is decoded; called by guarded_inputs() after every check passed."""
    return _read_png_gray(path)


def guarded_inputs(root: Path = ROOT, labeller: str | None = None, allow_partial: bool = False, side: int = SIDE) -> dict:
    """Checks 1-4, then the images and every labeller's masks (uint8, 0 none, 1 carbide, 2 shell, 3 unsure)."""
    root = Path(root)
    plan = plan_inputs(root, labeller, allow_partial)
    latest = verify_sha_log(root)[0]  # once more, just before reading: nothing may change after the plan
    labels_of = {}
    for r in plan["images"]:  # every label and every image sum first; no image is decoded before all pass
        labels = {}
        for name, p in plan["labellers"].items():
            rel = p["images"].get(r["page_id"])
            if rel is None:
                continue
            if sha256_file(root / rel) != latest[rel]:
                raise LabelGuardError(f"{rel} changed after the check")
            lab = _read_png_gray(root / rel)
            if lab.shape != (side, side) or lab.max(initial=0) > 3:
                raise LabelGuardError(f"{rel}: shape {lab.shape} or values outside 0..3")
            labels[name] = lab
        img_p = root / r["prepared_file"]
        if not img_p.resolve().is_relative_to((root / IMAGES_REL).resolve()):
            raise LabelGuardError(f"{r['prepared_file']} is not in {IMAGES_REL}")
        if sha256_file(img_p) != r["prepared_sha256"]:
            raise LabelGuardError(f"{r['prepared_file']} does not match its SHA-256 in {PREPARED_REL}")
        labels_of[r["page_id"]] = labels
    images = []
    for r in plan["images"]:
        img_p, labels = root / r["prepared_file"], labels_of[r["page_id"]]
        img = _read_image(img_p)
        if img.shape != (side, side) or img.dtype != np.uint8:
            raise LabelGuardError(f"{r['prepared_file']}: {img.shape} {img.dtype}, expected ({side}, {side}) uint8")
        images.append({"page_id": r["page_id"], "row": int(r["row"]), "prepared_file": r["prepared_file"],
                       "prepared_sha256": r["prepared_sha256"], "image": img, "labels": labels})
    return {**{k: v for k, v in plan.items() if k != "images"}, "images": images}


# ---------------------------------------------------------------- counts


def crop_origins(side: int = SIDE, crop: int = CROP) -> list[tuple[int, int]]:
    if side % crop:
        raise ValueError(f"side {side} is not a multiple of {crop}")
    return [(y, x) for y in range(0, side, crop) for x in range(0, side, crop)]


def crop_counts(pred: np.ndarray, lab: np.ndarray) -> dict:
    """pred: boolean mask; lab: 0 none, 1 carbide, 2 shell, 3 unsure. Unsure pixels are out of every count but n_px
    and n_pred_all."""
    valid = lab != 3
    ref, refc = (lab == 1) | (lab == 2), lab == 1
    p = pred & valid
    return {"n_px": int(lab.size), "n_valid": int(valid.sum()), "n_pred_all": int(pred.sum()), "n_pred_valid": int(p.sum()),
            "n_ref": int(ref.sum()), "n_ref_carbide": int(refc.sum()), "n_inter": int((p & ref).sum()),
            "n_union": int((p | ref).sum()), "n_inter_c": int((p & refc).sum()), "n_union_c": int((p | refc).sum())}


def count_rows(inputs: dict, key: dict, mask_fn, crop: int = CROP) -> list[dict]:
    """mask_fn(crop uint8) -> boolean mask. One row per image, crop and labeller."""
    rows = []
    for im in inputs["images"]:
        side = im["image"].shape[0]
        for c, (y, x) in enumerate(crop_origins(side, crop)):
            mask = np.asarray(mask_fn(im["image"][y:y + crop, x:x + crop]), bool)
            if mask.shape != (crop, crop):
                raise ValueError(f"mask shape {mask.shape}")
            for name, lab in im["labels"].items():
                rows.append({**key, "page_id": im["page_id"], "row": im["row"], "crop": c, "crop_y": y, "crop_x": x,
                             "labeller": name, "reference_labeller": name == inputs["reference"],
                             **crop_counts(mask, lab[y:y + crop, x:x + crop])})
    return rows


# ---------------------------------------------------------------- models


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_set_checkpoint(ck: dict, set_name: str, fold: str, seed: int, spec, specimen_of: dict, fold_check) -> None:
    """fold_check: scripts/e15_evaluate.py's check_model (fold, seed, training regions). Then the set's settings."""
    import e15_extra_images as ex
    import e16_shells as sh

    held = fold.split("_", 1)[1]
    fold_check(ck, fold, seed, held, spec, specimen_of, e15=False)
    s = ck["settings"]
    want15, want16 = set_name in ("e15", "e17"), set_name in ("e16", "e17")
    if ("e15_extra_file_ids" in s) != want15 or ("e16_shells" in s) != want16:
        raise SystemExit(f"{set_name} {fold} seed {seed}: checkpoint settings are not those of {set_name}")
    if want15:
        ex.check_checkpoint_extras(ck, held)
    if want16 and s["e16_shells"] != sh.SHELL:
        raise SystemExit(f"{set_name} {fold} seed {seed}: shell settings differ from e16_shells.SHELL")
    if set_name == "e17" and s.get("e17_shells_on_extra") != "BSE":
        raise SystemExit(f"e17 {fold} seed {seed}: checkpoint does not record the E17 painting")
    if set_name in ("starter", "e15", "e16") and "e17_shells_on_extra" in s:
        raise SystemExit(f"{set_name} {fold} seed {seed}: an E17 checkpoint")


def model_rows(inputs: dict, sets, args) -> list[dict]:
    import torch
    from ours.common import resolve_fold
    from ours.predict import load_model
    from reliable_sem.core import Dataset

    ev = _load_script("e15_evaluate")
    dataset = Dataset(ROOT / "data/processed")
    specimen_of = {r["roi"]: r["specimen"] for r in dataset.regions}
    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    dev = torch.device(args.device if use_cuda else "cpu")
    rows = []
    for set_name in sets:
        for fold in FOLDS:
            spec = resolve_fold(dataset, fold)
            for seed in SEEDS:
                final = ROOT / SETS[set_name] / fold / f"seed{seed}" / "final.pt"
                if use_cuda:
                    ev.ose.wait_for_gpu(args.min_gpu_free_gb)
                model, ck = load_model(final, dev)
                check_set_checkpoint(ck, set_name, fold, seed, spec, specimen_of, ev.check_model)
                key = {"set": set_name, "fold": fold, "seed": seed, "checkpoint_sha256": sha256_file(final)}

                def model_fn(inp):
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                        return model(inp)

                t0 = time.perf_counter()
                with torch.inference_mode():
                    rows += count_rows(inputs, key, lambda c: ev.predict16(model_fn, c, dev, args.tta_batch)[0]
                                       .astype(np.float32) > THRESHOLD)
                print(f"{set_name} {fold} seed {seed}: {len(inputs['images'])} images in {time.perf_counter() - t0:.0f} s",
                      flush=True)
                del model, ck
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
    return rows


def baseline_rows(inputs: dict) -> tuple[list[dict], list[dict]]:
    from reliable_sem.core import Dataset, ThresholdModel

    dataset = Dataset(ROOT / "data/processed")
    rows, means = [], []
    for held_out, train, _ in dataset.folds():
        fold = f"outer_{held_out}"
        means.append({"fold": fold, "training_fraction": float(np.mean([dataset.label(r["roi"]).mean() for r in train])),
                      "training_rois": ";".join(r["roi"] for r in train)})
        for method in ("otsu", "fitted"):
            m = ThresholdModel(method).fit(train, dataset.image, dataset.label)
            if held_out in m.training_specimens:
                raise SystemExit("baseline fitted on the held-out specimen")
            th, bright = m.parameters[BASELINE_VIEW]
            key = {"method": method, "fold": fold, "view": BASELINE_VIEW, "threshold": "otsu" if th is None else th,
                   "carbide_bright": bright}
            rows += count_rows(inputs, key, lambda c, m=m: m.predict(c, BASELINE_VIEW).mask)
    return rows, means


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labeller", help="the reference labeller (needed when more than one has saved labels)")
    ap.add_argument("--allow-partial", action="store_true", help="read only the images with saved, hashed labels")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    a = ap.parse_args(argv)
    out = ROOT / OUT_REL
    if (out / "predictions.csv").exists():
        raise SystemExit(f"{OUT_REL}/predictions.csv exists: E19 is run once")
    inputs = guarded_inputs(ROOT, a.labeller, a.allow_partial)  # refuses before any image is read
    print(f"guard passed: {inputs['log_entries']} hashed label files, reference labeller {inputs['reference']}, "
          f"{len(inputs['images'])} images" + (f", not labelled: {inputs['missing']}" if inputs["missing"] else ""), flush=True)
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    base, means = baseline_rows(inputs)
    write_rows(out / "baselines.csv", base)
    write_rows(out / "training_mean.csv", means)
    rows = model_rows(inputs, a.sets, a)
    write_rows(out / "predictions.csv", rows)
    prov = {"started": started, "finished": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "reference_labeller": inputs["reference"], "labellers": {k: sorted(v["images"]) for k, v in inputs["labellers"].items()},
            "images": [{k: im[k] for k in ("page_id", "row", "prepared_file", "prepared_sha256")} for im in inputs["images"]],
            "not_labelled": inputs["missing"], "superseded_log_lines": inputs["superseded"],
            "label_log_sha256": sha256_file(ROOT / SHA_LOG_REL), "sets": a.sets, "choices": "logs/e19_choices_before_run.md",
            "checkpoints": sorted({(r["set"], r["fold"], r["seed"], r["checkpoint_sha256"]) for r in rows})}
    (out / "predict_provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8")
    print(f"wrote predictions.csv ({len(rows)} rows), baselines.csv, training_mean.csv in {OUT_REL}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
