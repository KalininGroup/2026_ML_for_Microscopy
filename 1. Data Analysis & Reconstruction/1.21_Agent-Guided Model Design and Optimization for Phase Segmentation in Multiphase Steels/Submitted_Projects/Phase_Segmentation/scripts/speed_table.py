"""Measure how many epochs each arch x encoder x crop combination trains in the 8 minute budget.

Run once per platform before its agent runs, from the repo root, with the same data as the runs:

    export MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json
    python scripts/speed_table.py --platform split_v2

Each of the 18 combinations (3 archs x 3 encoders x 2 crops; every other setting from B0, seed 0)
trains for --seconds (default 60) through mh3.runner.run_experiment, the code path of every try,
one GPU job at a time. The result goes to results/<platform>/speed_table.json:

    {"device": "Tesla V100-SXM2-32GB", "seconds": 60, "budget_s": 480, "seed": 0,
     "epochs_per_budget": {"unet|resnet34|512": 263, ...}}

device is the GPU name the runs' train_meta.json records. A failed combination is written as null
and the script goes on. The file is written after every combination, so a crash keeps what was
measured; redo single combinations with --only. Run folders go to a temporary folder that is
deleted at the end (keep them with --runs-dir), never into the tracked results.

Scaling to the budget: train.py's clock starts after the model is built, but the first epoch still
holds the warm-up (CUDA and cuDNN start, data workers). So the step rate comes from the steps after
the first epoch line of train.log (train_meta.json's steps and train_seconds minus the first
epoch), the first epoch is added back once, and the step total is divided by the steps per epoch.
The last epoch of a real run is cut by the budget but counted, so the result is rounded up.
"""

import argparse
import itertools
import json
import math
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3.agent.training_facts import parse_train_log  # noqa: E402
from mh3.config import B0_CONFIG, FIXED, SEARCH_SPACE, validate_config  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 0
TRACK = "speed"


def combos():
    """The 18 keys 'arch|encoder|crop' in menu order."""
    return [f"{a}|{e}|{c}" for a, e, c in itertools.product(
        SEARCH_SPACE["arch"], SEARCH_SPACE["encoder"], SEARCH_SPACE["crop"])]


def config_for(key):
    """B0 config with this key's arch, encoder and crop."""
    arch, encoder, crop = key.split("|")
    return validate_config({**B0_CONFIG, "arch": arch, "encoder": encoder, "crop": int(crop)})


def select_keys(only):
    """Keys to measure: all, or those named in the comma list (kept in menu order). ValueError on unknown."""
    keys = combos()
    if not only:
        return keys
    wanted = [k.strip() for k in only.split(",") if k.strip()]
    unknown = [k for k in wanted if k not in keys]
    if unknown:
        raise ValueError(f"unknown combination(s): {', '.join(unknown)}. Known: {', '.join(keys)}")
    return [k for k in keys if k in wanted]


def default_out(platform):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", platform) or ".." in platform:
        raise ValueError(f"platform must be a plain folder name, got {platform!r}")
    return os.path.join(REPO, "results", platform, "speed_table.json")


def scale_epochs(meta, log_rows, budget_s):
    """Epochs a run of budget_s seconds trains, from a short run's train_meta and train.log rows.

    Returns None when the short run gives no rate.
    """
    try:
        steps, seconds = int(meta["steps"]), float(meta["train_seconds"])
        per_epoch = int(meta["n_train"]) // int(meta["batch_size"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if steps <= 0 or seconds <= 0 or per_epoch <= 0:
        return None
    first = log_rows[0] if len(log_rows) >= 2 else None
    if first and first["steps"] == per_epoch and 0 < first["t"] < seconds and steps > first["steps"]:
        rate = (steps - first["steps"]) / (seconds - first["t"])
        total = first["steps"] + rate * (budget_s - first["t"])
    else:  # the short run did not get past its first epoch: plain scale
        total = steps / seconds * budget_s
    return max(1, math.ceil(total / per_epoch - 1e-9))


def measure(key, seconds, runs_dir, run_kwargs=None):
    """Train one combination for `seconds`. Returns (epochs per budget or None, device or None, error or None)."""
    from mh3.runner import run_experiment

    try:
        res = run_experiment(config_for(key), TRACK, seed=SEED, idea=f"speed table {key}", actor="speed_table",
                             budget_s=seconds, timeout_s=max(900, seconds + 600), results_dir=runs_dir,
                             **(run_kwargs or {}))
    except Exception as e:  # one bad combination must not stop the table
        return None, None, f"{type(e).__name__}: {e}"
    if res.status != "ok":
        return None, None, res.error or "run failed"
    try:
        with open(os.path.join(res.run_dir, "train_meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError) as e:
        return None, None, f"no train_meta.json: {e}"
    epochs = scale_epochs(meta, parse_train_log(os.path.join(res.run_dir, "train.log")), FIXED["budget_s"])
    if epochs is None:
        return None, meta.get("device"), "no training rate in the run"
    print(f"  {meta.get('epochs')} epochs, {meta.get('steps')} steps in {float(meta.get('train_seconds', 0)):.1f} s"
          f" -> {epochs} epochs in {FIXED['budget_s']} s", flush=True)
    return epochs, meta.get("device"), None


def write_table(path, table):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", required=True, help="results folder name of the platform, e.g. split_v2")
    ap.add_argument("--seconds", type=float, default=60, help="training seconds per combination (default 60)")
    ap.add_argument("--out", default=None, help="default: results/<platform>/speed_table.json")
    ap.add_argument("--only", default=None, metavar="KEYS",
                    help="comma list of arch|encoder|crop keys to (re)measure; the others in --out are kept")
    ap.add_argument("--runs-dir", default=None,
                    help="keep the run folders here (default: a temporary folder, deleted at the end)")
    ap.add_argument("--dry-run", action="store_true", help="list the combinations and the output path, train nothing")
    args = ap.parse_args(argv)

    try:
        out = os.path.abspath(args.out or default_out(args.platform))
        keys = select_keys(args.only)
    except ValueError as e:
        ap.error(str(e))
    seconds = int(args.seconds) if float(args.seconds).is_integer() else args.seconds

    print(f"speed table for {args.platform}: {len(keys)} combination(s), {seconds} s each, seed {SEED}, "
          f"scaled to {FIXED['budget_s']} s")
    print(f"output: {out}")
    if args.dry_run:
        for i, key in enumerate(keys, 1):
            print(f"  [{i}/{len(keys)}] {key}")
        return 0

    table = {"device": None, "seconds": seconds, "budget_s": FIXED["budget_s"], "seed": SEED,
             "epochs_per_budget": {}}
    if args.only and os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            old = json.load(fh)
        table["device"] = old.get("device")
        table["epochs_per_budget"] = dict(old.get("epochs_per_budget") or {})
        if old.get("seconds", seconds) != seconds:
            print(f"WARNING: {out} was measured with {old['seconds']} s runs, this one uses {seconds} s",
                  file=sys.stderr)

    tmp = None if args.runs_dir else tempfile.TemporaryDirectory(prefix="mh3-speed-", ignore_cleanup_errors=True)
    runs_dir = args.runs_dir or tmp.name
    print(f"run folders: {runs_dir}" + (" (temporary)" if tmp else ""))
    failed = 0
    try:
        for i, key in enumerate(keys, 1):
            print(f"[{i}/{len(keys)}] {key}", flush=True)
            epochs, device, error = measure(key, args.seconds, runs_dir)
            if device and table["device"] and device != table["device"]:
                print(f"ERROR: this run trained on {device}, {out} is from {table['device']}. "
                      f"Write a new table with --out, do not mix platforms.", file=sys.stderr)
                return 1
            table["device"] = table["device"] or device
            if error:
                failed += 1
                print(f"  FAILED, written as null: {error}", file=sys.stderr, flush=True)
            measured = dict(table["epochs_per_budget"], **{key: epochs})
            table["epochs_per_budget"] = {k: measured[k] for k in combos() if k in measured}
            write_table(out, table)
    finally:
        if tmp:
            tmp.cleanup()
    print(f"done: {len(keys) - failed} measured, {failed} failed, device {table['device']}, written to {out}")
    print(f"Now run: python scripts/menu_facts.py --platform {args.platform} --write and commit docs/briefing/briefing.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
