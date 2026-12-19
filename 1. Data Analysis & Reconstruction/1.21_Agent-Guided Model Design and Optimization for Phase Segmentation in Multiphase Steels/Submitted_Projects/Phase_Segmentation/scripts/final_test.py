"""Score each track's final model on the test images, once (T12; R4).

    export MH3_DATA=... MH3_RESULTS=...      # the folder with logbook/ and runs/
    python scripts/final_test.py --dry-val   # rehearsal on the validation images, as often as you like
    python scripts/final_test.py             # the real thing: B0, B2 and B3 on the 7 test images

The final model of a track is chosen on validation only: its kept try with the
highest validation martensite IoU. A track that kept nothing ends on the B0
configuration, so it is scored with the B0 run of the lowest seed (B0 itself too).
The saved weights of that run (runs/<run_id>/weights.pt) are loaded; nothing is
trained here, and a missing weights file stops the script before any test image
is read.

Every real scoring is written to <results>/test_exposure.jsonl (when, which run,
which config). A track that is already in that file is refused unless --force,
and a forced scoring is recorded as forced.

Writes <results>/final_test_<track>.json and final_test_pred/<track>/<id>.png.
With --dry-val the files are called dryrun_val_* and carry "dry_run": true;
they are never a test result and leave no exposure record.
"""

import argparse
import json
import os
import sys
import time

from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from mh3._deps import load_pair, load_split, read_rows, score_set  # noqa: E402
from mh3.predict import load_model, predict  # noqa: E402

TRACKS = ("B0", "B2", "B3")


def select(track, results):
    """(logbook row of the run whose weights are the track's final model, why this one)."""
    rows = read_rows(track, results)
    if not rows:
        sys.exit(f"{track}: no logbook at {results}/logbook/{track}.jsonl")
    kept = [r for r in rows if r.get("decision") == "keep" and r.get("val")]
    if kept:  # same rule as best_kept() in the agent loop
        return max(kept, key=lambda r: r["val"]["iou_martensite"]), "best kept try on validation"
    b0 = [r for r in read_rows("B0", results) if r.get("status") == "ok" and r.get("val")]
    if not b0:
        sys.exit(f"{track}: nothing kept, and no successful B0 run in {results}/logbook/B0.jsonl to fall back on")
    why = "B0 run with the lowest seed"
    if track != "B0":
        why = f"no kept try in {track}, so its final configuration is B0: " + why
    return min(b0, key=lambda r: r.get("seed", 0)), why


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--track", nargs="+", default=list(TRACKS))
    ap.add_argument("--dry-val", action="store_true",
                    help="rehearsal: score the validation images, write dryrun_val_* files, record no exposure")
    ap.add_argument("--force", action="store_true", help="score a track on test again; recorded as forced")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    results = os.environ.get("MH3_RESULTS", "results")
    split_path = os.environ.get("MH3_SPLIT", os.path.join(REPO, "data", "splits", "split_v2.json"))
    split_name, prefix = ("val", "dryrun_val") if args.dry_val else ("test", "final_test")
    exposure_path = os.path.join(results, "test_exposure.jsonl")
    exposed = set()
    if os.path.exists(exposure_path):
        with open(exposure_path) as fh:
            exposed = {json.loads(line)["track"] for line in fh if line.strip()}

    # Check every track before any test image is read, so a problem never leaves half an exposure.
    chosen = {}
    for track in args.track:
        row, why = select(track, results)
        run_dir = os.path.join(results, "runs", str(row.get("run_id")))
        if not os.path.exists(os.path.join(run_dir, "weights.pt")):
            sys.exit(f"{track}: the selected run is {row.get('run_id')} (try {row.get('try')}, {why}) but "
                     f"{run_dir}/weights.pt is missing. Copy the run folder from the machine that trained it; "
                     "this script does not retrain.")
        if not args.dry_val and track in exposed and not args.force:
            sys.exit(f"{track} was already scored on the test images (see {exposure_path}). "
                     "Scoring it again is test exposure (R4); pass --force only if the team agrees.")
        chosen[track] = (row, why, run_dir)

    ids = load_split(split_path)[split_name]
    pairs = {sid: load_pair(sid) for sid in ids}
    gts = {sid: mask for sid, (_, mask) in pairs.items()}
    for track, (row, why, run_dir) in chosen.items():
        model, cfg = load_model(run_dir, args.device)
        preds = {sid: predict(model, cfg, image) for sid, (image, _) in pairs.items()}
        record = {
            "track": track, "dry_run": args.dry_val, "split": split_name,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": row["run_id"], "try": row.get("try"),
            "seed": row.get("seed"), "config": cfg, "selected_by": why, "val": row["val"],
            "scores": score_set(preds, gts),
        }
        if not args.dry_val:  # the exposure is recorded before anybody sees a number
            with open(exposure_path, "a") as fh:
                fh.write(json.dumps({k: record[k] for k in ("time", "track", "run_id", "try", "config", "selected_by")}
                                    | {"split_file": os.path.basename(split_path), "test_ids": ids,
                                       "forced": args.force}) + "\n")
        pred_dir = os.path.join(results, f"{prefix}_pred", track)
        os.makedirs(pred_dir, exist_ok=True)
        for sid, pred in preds.items():
            Image.fromarray(pred).save(os.path.join(pred_dir, f"{sid}.png"))
        out = os.path.join(results, f"{prefix}_{track}.json")
        with open(out, "w") as fh:
            json.dump(record, fh, indent=2)
        s = record["scores"]
        print(f"{track} [{'DRY RUN, validation' if args.dry_val else 'TEST'}] run {row['run_id']} ({why}): "
              f"martensite IoU {s['iou_martensite']:.4f} (logbook val {row['val']['iou_martensite']:.4f}), "
              f"mIoU {s['miou']:.4f}, fraction MAE {s['frac_mae_pp']:.2f} pp -> {out}")


if __name__ == "__main__":
    main()
