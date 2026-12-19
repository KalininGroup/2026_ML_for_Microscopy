"""Rescore a track's finished runs from their saved predictions, without training.

Use it when the scoring module changes, e.g. B0 ran before T2's metrics.py
existed and so has none of the ferrite, boundary and region scores:

    export MH3_DATA=~/mh3data MH3_RESULTS=~/results-split-v2
    python scripts/rescore_runs.py --track B0
    python scripts/summarize_track.py --track B0

For every successful logbook row it reads runs/<run_id>/pred_val/*.png, scores
them against the ground truth with the current score_set, rewrites
scores_val.json and error_maps_val/, and puts the new scores into the row. The
old scores_val.json is kept as scores_val.before.json, and every score that
existed before is compared with its new value: a change larger than 1e-9 stops
the script with an error, since rescoring must only add scores, never move them.
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3._deps import error_map, load_pair, load_split, score_set  # noqa: E402


def rescore_run(run_dir, split_path):
    ids = load_split(split_path)["val"]
    images, gts, preds = {}, {}, {}
    for sid in ids:
        images[sid], gts[sid] = load_pair(sid)
        preds[sid] = np.asarray(Image.open(os.path.join(run_dir, "pred_val", f"{sid}.png")))
    val = score_set(preds, gts)
    maps = os.path.join(run_dir, "error_maps_val")
    os.makedirs(maps, exist_ok=True)
    for sid in ids:
        Image.fromarray(error_map(images[sid], preds[sid], gts[sid])).save(os.path.join(maps, f"{sid}.png"))
    return val


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--track", required=True)
    ap.add_argument("--split", default=None, help="split file; default: the one in each run's job.json")
    args = ap.parse_args()

    results = os.environ.get("MH3_RESULTS", "results")
    logbook = os.path.join(results, "logbook", f"{args.track}.jsonl")
    with open(logbook) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    for row in rows:
        if row.get("status") != "ok":
            continue
        run_dir = os.path.join(results, "runs", row["run_id"])
        with open(os.path.join(run_dir, "job.json")) as fh:
            split_path = args.split or json.load(fh)["split_path"]
        new = rescore_run(run_dir, split_path)
        scores = os.path.join(run_dir, "scores_val.json")
        with open(scores) as fh:
            old = json.load(fh)
        moved = {k: (v, new.get(k)) for k, v in old.items() if isinstance(v, (int, float))
                 and not (isinstance(new.get(k), (int, float)) and abs(new[k] - v) <= 1e-9)}
        if moved:
            raise SystemExit(f"{row['run_id']}: rescoring changed existing scores {moved}; nothing written")
        shutil.copy2(scores, os.path.join(run_dir, "scores_val.before.json"))
        with open(scores, "w") as fh:
            json.dump(new, fh, indent=2)
        row["val"] = {k: v for k, v in new.items() if k != "per_image"}
        added = sorted(set(row["val"]) - set(old))
        print(f"{row['run_id']}: existing scores unchanged, added {len(added)}: {', '.join(added)}")

    with open(logbook, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"updated {logbook}")


if __name__ == "__main__":
    main()
