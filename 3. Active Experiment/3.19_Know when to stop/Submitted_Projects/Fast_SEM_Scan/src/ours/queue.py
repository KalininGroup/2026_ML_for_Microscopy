"""Run the training plan strictly one model at a time: train, then predict, per model.

    python -m ours.queue --stages outer0 inner0 outer12 [--wait-for-file PATH]

Stages (specimens are read from the dataset, sorted):
  outer0   the three outer folds, seed 0              -> marker <out-root>/OUTER_SEED0_DONE
  inner0   the three inner folds, seed 0              -> marker <out-root>/INNER_SEED0_DONE
  outer12  the three outer folds, seeds 1 and 2       -> marker <out-root>/OUTER_SEED12_DONE

A model whose final.pt and complete cache exist is skipped; a model with final.pt
but an incomplete cache is only predicted; a partial training resumes from last.pt.
Each model runs in its own child process. A failure is appended to
<log-dir>/queue_errors.log and the queue moves on to the next model; then the
stage marker is not written, <out-root>/<MARKER>_FAILED is, and the exit code is 1.
Must be started with `python -m ours.queue` (running this file directly would
shadow the standard-library queue module).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from reliable_sem.core import Dataset

from .common import now_stamps, run_dir
from .predict import cache_complete
from .train import ensure_log_row

STAGES = {
    "outer0": ("outer", (0,), "OUTER_SEED0_DONE"),
    "inner0": ("inner", (0,), "INNER_SEED0_DONE"),
    "outer12": ("outer", (1, 2), "OUTER_SEED12_DONE"),
}


def say(msg: str) -> None:
    print(f"[queue {now_stamps()['local']}] {msg}", flush=True)


def stage_models(data, stage: str) -> list[tuple[str, int]]:
    kind, seeds, _ = STAGES[stage]
    specimens = sorted({r["specimen"] for r in Dataset(data).regions})
    return [(f"{kind}_{s}", seed) for seed in seeds for s in specimens]


def log_error(log_dir, fold, seed, phase, detail) -> None:
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    stamp = now_stamps()
    with (path / "queue_errors.log").open("a", encoding="utf-8") as f:
        f.write(f"{stamp['local']}\t{stamp['utc']}\t{fold}\tseed{seed}\t{phase}\t{detail}\n")


def run_child(args_list: list[str]) -> int:
    cmd = [sys.executable, "-u", "-m", *args_list]
    say("run: " + " ".join(cmd[1:]))
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    return subprocess.run(cmd, env=env).returncode


def wait_for(path: Path, poll: float) -> None:
    say(f"waiting for {path} (poll every {poll:g} s)")
    t0 = time.time()
    while not path.exists():
        time.sleep(poll)
        if int(time.time() - t0) % 600 < poll:
            say(f"still waiting for {path} ({(time.time() - t0) / 60:.0f} min)")
    say(f"found {path}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", nargs="+", required=True, choices=sorted(STAGES))
    ap.add_argument("--wait-for-file", type=Path, help="block until this file exists")
    ap.add_argument("--poll-seconds", type=float, default=30.0)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--train-data", default="data/processed_full")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--cache-root", default="cache/probs")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--steps", type=int, help="smoke tests only")
    ap.add_argument("--batch", type=int, help="smoke tests only")
    ap.add_argument("--patch", type=int, help="smoke tests only")
    ap.add_argument("--loader", default=None, help="passed to ours.train")
    ap.add_argument("--workers", type=int, default=None, help="passed to ours.train")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.wait_for_file:
        wait_for(a.wait_for_file, a.poll_seconds)
    failures = []
    for stage in a.stages:
        models = stage_models(a.data, stage)
        marker = Path(a.out_root) / STAGES[stage][2]
        say(f"stage {stage}: {len(models)} models: " + ", ".join(f"{f}/seed{s}" for f, s in models))
        stage_failed = []
        for fold, seed in models:
            common = ["--data", a.data, "--fold", fold, "--seed", str(seed), "--out-root", a.out_root]
            final = run_dir(a.out_root, fold, seed) / "final.pt"
            if final.exists():
                ensure_log_row(final, a.log_dir)  # a run killed just before logging gets its row
            if final.exists() and cache_complete(a.data, a.cache_root, a.out_root, fold, seed):
                say(f"skip {fold}/seed{seed}: final.pt and complete cache exist")
                continue
            if not final.exists():
                cmd = ["ours.train", *common, "--train-data", a.train_data, "--log-dir", a.log_dir]
                for key in ("steps", "batch", "patch", "loader", "workers"):
                    value = getattr(a, key)
                    if value is not None:
                        cmd += [f"--{key}", str(value)]
                try:
                    code = run_child(cmd)
                except Exception as e:  # e.g. the interpreter could not be started
                    code = f"exception {e!r}"
                if code != 0 or not final.exists():
                    detail = f"exit code {code}" + ("" if final.exists() else "; final.pt missing")
                    say(f"FAILED training {fold}/seed{seed}: {detail}")
                    log_error(a.log_dir, fold, seed, "train", detail)
                    stage_failed.append((fold, seed, "train"))
                    continue
            else:
                say(f"{fold}/seed{seed}: final.pt exists, cache incomplete: predicting only")
            try:
                code = run_child(["ours.predict", *common, "--cache-root", a.cache_root])
            except Exception as e:
                code = f"exception {e!r}"
            if code != 0 or not cache_complete(a.data, a.cache_root, a.out_root, fold, seed):
                detail = f"exit code {code}; cache complete: " + str(
                    cache_complete(a.data, a.cache_root, a.out_root, fold, seed))
                say(f"FAILED predicting {fold}/seed{seed}: {detail}")
                log_error(a.log_dir, fold, seed, "predict", detail)
                stage_failed.append((fold, seed, "predict"))
                continue
            say(f"finished {fold}/seed{seed}")
        stamp = now_stamps()
        lines = [f"{stamp['local']}", f"{stamp['utc']}"] + [f"{f}/seed{s}" for f, s in models]
        if stage_failed:
            fail = marker.with_name(marker.name + "_FAILED")
            fail.parent.mkdir(parents=True, exist_ok=True)
            fail.write_text("\n".join(lines + [f"FAILED {f}/seed{s} ({p})" for f, s, p in stage_failed]) + "\n")
            say(f"stage {stage}: {len(stage_failed)} failure(s); wrote {fail}, not {marker}")
            failures += stage_failed
        else:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("\n".join(lines) + "\n")
            marker.with_name(marker.name + "_FAILED").unlink(missing_ok=True)
            say(f"stage {stage} complete: wrote {marker}")
    if failures:
        say(f"done with {len(failures)} failure(s); see {Path(a.log_dir) / 'queue_errors.log'}")
        return 1
    say("all stages complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
