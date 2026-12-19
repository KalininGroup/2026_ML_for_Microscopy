"""E15 (post hoc): train one outer U-Net with the extra PFIB/Zeiss images of its training specimens.

    .venv/Scripts/python.exe -I -u scripts/e15_train_extra.py --fold outer_AsCast --seed 0

Choices fixed before the run: logs/e15_choices_before_run.md. This wraps src/ours/train.py (called, not
copied; no file of src/ours is edited, so the code hashes the runs record are unchanged):
- the fold's extra-image list is built and guarded first (scripts/e15_extra_images.py); a view of the
  held-out specimen raises LeakageError before anything is loaded;
- every extra image is read through ExtraAccess (SHA256 checked, own mask checked equal to the region's
  label used by the starter images);
- inside ours.train for this process only: PatchSource -> the half-starter, half-extra source;
  fold_settings -> the unchanged SETTINGS plus three e15_* keys (the extra file ids, the sampling rule,
  the extra-image count), so config.json and final.pt record them; the training-log functions -> one row
  per finished run in logs/e15_training_log.csv (the columns of logs/training_log.csv plus extra_images).
Output: runs_e15/<fold>/seed<k>/{config.json, train_log.jsonl, final.pt, train_summary.json, e15_extra.json}.
last.pt is deleted when the run ends (ours.train default).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import e15_extra_images as ex  # noqa: E402
from ours import train as ours_train  # noqa: E402
from ours.common import LeakageError, TrainingAccess, resolve_fold, run_dir, sha256_file  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

LOG_CSV = ROOT / "logs" / "e15_training_log.csv"
LOG_FIELDS = [*ours_train.LOG_FIELDS, "extra_images"]
PATCHED = ("PatchSource", "fold_settings", "append_log_row", "ensure_log_row")


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append_e15_row(row: dict, log_csv: Path = LOG_CSV) -> Path:
    log_csv = Path(log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not log_csv.exists() or log_csv.stat().st_size == 0
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return log_csv


def ensure_e15_row(final_path: Path, log_csv: Path = LOG_CSV) -> None:
    sha = sha256_file(final_path)
    if Path(log_csv).exists():
        with Path(log_csv).open(newline="", encoding="utf-8") as f:
            if any(r.get("sha256_final") == sha for r in csv.DictReader(f)):
                return
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    append_e15_row({**ck["record"], "sha256_final": sha,
                    "extra_images": len(ck["settings"]["e15_extra_file_ids"])}, log_csv)
    print(f"appended missing E15 training-log row for {final_path}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", required=True, help="outer_<specimen>")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--train-data", default="data/processed_full")
    ap.add_argument("--out-root", default="runs_e15")
    ap.add_argument("--log-csv", default=str(LOG_CSV))
    ap.add_argument("--steps", type=int, help="smoke tests only")
    ap.add_argument("--checkpoint-every", type=int, help="smoke tests only")
    ap.add_argument("--loader", default="threads")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    held_out = ex.held_out_of(a.fold)
    log_csv = Path(a.log_csv)
    out = run_dir(a.out_root, a.fold, a.seed)

    # 1. The guarded list (raises LeakageError on any view of the held-out specimen).
    rows = ex.select_extra(a.fold)
    spec = resolve_fold(Dataset(a.data), a.fold)
    train_ds = Dataset(a.train_data)
    tspec = resolve_fold(train_ds, a.fold)
    if tspec.train_rois != spec.train_rois or held_out in tspec.train_specimens:
        raise LeakageError(f"{a.fold}: folds disagree or include {held_out}")
    if not set(rows.roi) <= set(tspec.train_rois):
        raise LeakageError(f"{a.fold}: extra images of regions outside the fold's training regions")
    ids = [int(f) for f in rows.file_id]

    # 2. Load the extra images through the guarded access; check every own mask against the region label.
    access = TrainingAccess(train_ds, tspec)
    extra = ex.ExtraAccess(a.fold, rows)
    region_label = {roi: access.label(roi) for roi in sorted(set(rows.roi))}
    extra_images, extra_roi = {}, {}
    for r in rows.itertuples(index=False):
        fid = int(r.file_id)
        img = extra.image(fid)
        if img.shape != region_label[r.roi].shape:
            raise ValueError(f"file {fid}: frame {img.shape} != region frame {region_label[r.roi].shape}")
        if not extra.label_matches(fid, region_label[r.roi]):
            raise ValueError(f"file {fid}: own mask differs from the label of {r.roi}")
        extra_images[fid], extra_roi[fid] = img, r.roi
    del region_label
    by_group = rows.groupby(["sem", "detector", "dwell_cat"]).file_id.apply(lambda s: [int(x) for x in s])
    record = {
        "fold": a.fold, "seed": a.seed, "held_out_specimen": held_out,
        "training_specimens": sorted(tspec.train_specimens), "n_extra_images": len(ids),
        "extra_file_ids": ids,
        "extra_by_group": {f"{s} {d} {c}": v for (s, d, c), v in by_group.items()},
        "extra_sha256": {str(fid): sha for (fid, kind), sha in extra.sha.items() if kind == "image" and fid in ids},
        "never_used": list(ex.NEVER_SEMS) + ["InLens", "every view of " + held_out],
        "sampling": ex.SAMPLING,
        "labels": "the region's label array from data/processed_full (each own mask checked pixel-identical)",
        "script_sha256": {p: file_sha(ROOT / "scripts" / p) for p in ("e15_extra_images.py", "e15_train_extra.py")},
        "choices": "logs/e15_choices_before_run.md",
    }
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "e15_extra.json"
    if rec_path.exists():
        old = json.loads(rec_path.read_text(encoding="utf-8"))
        if old["extra_file_ids"] != ids:
            raise SystemExit(f"{rec_path} lists other extra images; use another --out-root")
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{a.fold} seed {a.seed}: {len(ids)} extra images of {sorted(tspec.train_specimens)} "
          f"(held out {held_out}, never loaded); own masks equal the region labels", flush=True)

    # 3. Patch ours.train for this process only, then run its main() unchanged.
    orig_fold_settings = ours_train.fold_settings

    def fold_settings(args):
        s = orig_fold_settings(args)
        return {**s, "e15_extra_file_ids": ids, "e15_sampling": ex.SAMPLING, "e15_extra_images": len(ids)}

    def patch_source(images, targets, rois, settings, seed):
        if list(rois) != list(tspec.train_rois):
            raise LeakageError(f"unexpected training regions {rois}")
        starter = ex.PatchSource(images, targets, rois, settings, seed)
        return ex.MixedPatchSource(starter, ex.extra_source(extra_images, extra_roi, targets, settings, seed))

    ours_train.fold_settings = fold_settings
    ours_train.PatchSource = patch_source
    ours_train.append_log_row = lambda log_dir, row: append_e15_row(
        {**row, "extra_images": len(ids)}, log_csv)
    ours_train.ensure_log_row = lambda final_path, log_dir: ensure_e15_row(final_path, log_csv)
    argv2 = ["--data", a.data, "--train-data", a.train_data, "--fold", a.fold, "--seed", str(a.seed),
             "--out-root", a.out_root, "--log-dir", str(log_csv.parent), "--loader", a.loader,
             "--workers", str(a.workers), "--device", a.device]
    if a.steps:
        argv2 += ["--steps", str(a.steps)]
    if a.checkpoint_every:
        argv2 += ["--checkpoint-every", str(a.checkpoint_every)]
    return ours_train.main(argv2)


if __name__ == "__main__":
    sys.exit(main())
