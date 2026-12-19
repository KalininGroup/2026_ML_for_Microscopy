"""E16 (post hoc): train one outer U-Net with painted carbide shells in BSE training patches.

    .venv/Scripts/python.exe -I -u scripts/e16_train.py --fold outer_Q980_9h_AC --seed 0

Choices fixed before the run: logs/e16_choices_before_run.md. This wraps src/ours/train.py (called, not
copied; no file of src/ours is edited, so the code hashes the runs record are unchanged). Inside
ours.train, for this process only:
- load_training_arrays -> the unchanged loader, then the binary labels of the same training regions
  through the same TrainingAccess (a held-out region raises LeakageError and is never loaded);
- PatchSource -> scripts/e16_shells.ShellPatchSource (same params per sample; shells painted on half of
  the BSE samples, own generator; labels and targets unchanged);
- fold_settings -> the unchanged SETTINGS plus one key, e16_shells, so config.json and final.pt record it;
- the training-log functions -> one row per finished run in logs/e16_training_log.csv (the columns of
  logs/training_log.csv plus shells).
No extra image is used. Output: runs_e16/<fold>/seed<k>/{config.json, train_log.jsonl, final.pt,
train_summary.json, e16_shells.json}. last.pt is deleted when the run ends (ours.train default).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import e16_shells as sh  # noqa: E402
from ours import train as ours_train  # noqa: E402
from ours.common import LeakageError, resolve_fold, run_dir, sha256_file  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

LOG_CSV = ROOT / "logs" / "e16_training_log.csv"
LOG_FIELDS = [*ours_train.LOG_FIELDS, "shells"]
PATCHED = ("PatchSource", "fold_settings", "append_log_row", "ensure_log_row", "load_training_arrays")
CHOICES = ROOT / "logs" / "e16_choices_before_run.md"
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")


def append_e16_row(row: dict, log_csv: Path = LOG_CSV) -> Path:
    log_csv = Path(log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not log_csv.exists() or log_csv.stat().st_size == 0
    with log_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return log_csv


def ensure_e16_row(final_path: Path, log_csv: Path = LOG_CSV) -> None:
    sha = sha256_file(final_path)
    if Path(log_csv).exists():
        with Path(log_csv).open(newline="", encoding="utf-8") as f:
            if any(r.get("sha256_final") == sha for r in csv.DictReader(f)):
                return
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    append_e16_row({**ck["record"], "sha256_final": sha, "shells": sh.describe(ck["settings"]["e16_shells"])},
                   log_csv)
    print(f"appended missing E16 training-log row for {final_path}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", required=True, help="outer_<specimen>")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--train-data", default="data/processed_full")
    ap.add_argument("--out-root", default="runs_e16")
    ap.add_argument("--log-csv", default=str(LOG_CSV))
    ap.add_argument("--steps", type=int, help="smoke tests only")
    ap.add_argument("--checkpoint-every", type=int, help="smoke tests only")
    ap.add_argument("--log-every", type=int, help="timing runs only")
    ap.add_argument("--loader", default="threads")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    kind, _, held_out = a.fold.partition("_")
    if kind != "outer" or held_out not in SPECIMENS:
        raise SystemExit(f"E16 trains outer folds only, got {a.fold!r}")
    log_csv = Path(a.log_csv)
    out = run_dir(a.out_root, a.fold, a.seed)

    spec = resolve_fold(Dataset(a.data), a.fold)
    tspec = resolve_fold(Dataset(a.train_data), a.fold)
    if tspec.train_rois != spec.train_rois or held_out in tspec.train_specimens:
        raise LeakageError(f"{a.fold}: folds disagree or include {held_out}")

    record = {
        "fold": a.fold, "seed": a.seed, "held_out_specimen": held_out,
        "training_specimens": sorted(tspec.train_specimens), "training_rois": tspec.train_rois,
        "e16_shells": sh.SHELL, "extra_images": 0,
        "choices": "logs/e16_choices_before_run.md", "choices_sha256": sha256_file(CHOICES),
        "script_sha256": {p: sha256_file(ROOT / "scripts" / p) for p in ("e16_shells.py", "e16_train.py")},
    }
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "e16_shells.json"
    if rec_path.exists():
        old = json.loads(rec_path.read_text(encoding="utf-8"))
        if old["e16_shells"] != sh.SHELL:
            raise SystemExit(f"{rec_path} records other shell settings; use another --out-root")
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{a.fold} seed {a.seed}: shells painted on BSE patches ({sh.describe()}); training specimens "
          f"{sorted(tspec.train_specimens)}, held out {held_out} (never loaded)", flush=True)

    # Patch ours.train for this process only, then run its main() unchanged.
    orig_fold_settings = ours_train.fold_settings
    orig_load = ours_train.load_training_arrays
    held = {}

    def fold_settings(args):
        return {**orig_fold_settings(args), "e16_shells": sh.SHELL}

    def load_training_arrays(access, settings):
        images, targets = orig_load(access, settings)
        if access.spec.train_rois != tspec.train_rois:
            raise LeakageError(f"unexpected training regions {access.spec.train_rois}")
        held["labels"] = sh.load_shell_labels(access, access.spec.train_rois)
        return images, targets

    def patch_source(images, targets, rois, settings, seed):
        if list(rois) != list(tspec.train_rois):
            raise LeakageError(f"unexpected training regions {rois}")
        return sh.ShellPatchSource(images, targets, rois, settings, seed, labels=held.pop("labels"),
                                   shell=settings["e16_shells"])

    ours_train.fold_settings = fold_settings
    ours_train.load_training_arrays = load_training_arrays
    ours_train.PatchSource = patch_source
    ours_train.append_log_row = lambda log_dir, row: append_e16_row({**row, "shells": sh.describe()}, log_csv)
    ours_train.ensure_log_row = lambda final_path, log_dir: ensure_e16_row(final_path, log_csv)
    argv2 = ["--data", a.data, "--train-data", a.train_data, "--fold", a.fold, "--seed", str(a.seed),
             "--out-root", a.out_root, "--log-dir", str(log_csv.parent), "--loader", a.loader,
             "--workers", str(a.workers), "--device", a.device]
    for flag, value in (("--steps", a.steps), ("--checkpoint-every", a.checkpoint_every),
                        ("--log-every", a.log_every)):
        if value:
            argv2 += [flag, str(value)]
    return ours_train.main(argv2)


if __name__ == "__main__":
    sys.exit(main())
