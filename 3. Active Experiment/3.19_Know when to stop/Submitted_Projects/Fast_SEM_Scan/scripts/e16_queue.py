"""E16: train the 9 outer models one at a time (seed 0 for the three folds, then seed 1, then seed 2).

    .venv/Scripts/python.exe -I -u scripts/e16_queue.py

Each model runs in its own child process (scripts/e16_train.py). A model with final.pt is skipped.
Same waits and stops as scripts/e15_queue.py (its resource checks are imported): before each run, free
disk (stop below 2 GB), available host RAM and commit headroom, free GPU memory (wait while short, up to
30 minutes, then start anyway and say so). While a run trains, disk is checked every 30 s. A failed run
is logged to logs/e16_queue_errors.log and resumed once from its checkpoint; a second failure of the same
run stops the queue. Training not finished by Wed 16 Dec 12:00 EST stops it.
Stop conditions: logs/e16_choices_before_run.md.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


q15 = _load_script("e15_queue")  # host_memory_gb, gpu_free_gb, disk_free_gb and the thresholds

FOLDS = ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC")
SEEDS = (0, 1, 2)
OUT_ROOT = ROOT / "runs_e16"
ERRORS = ROOT / "logs" / "e16_queue_errors.log"
DEADLINE = dt.datetime(2026, 12, 16, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
MIN_DISK_GB, MIN_AVAIL_GB = q15.MIN_DISK_GB, q15.MIN_AVAIL_GB
MIN_COMMIT_GB, MIN_GPU_FREE_GB = q15.MIN_COMMIT_GB, q15.MIN_GPU_FREE_GB


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def say(msg: str) -> None:
    print(f"[e16-queue {now().isoformat(timespec='seconds')}] {msg}", flush=True)


def log_error(fold: str, seed: int, detail: str) -> None:
    ERRORS.parent.mkdir(parents=True, exist_ok=True)
    with ERRORS.open("a", encoding="utf-8") as f:
        f.write(f"{now().isoformat(timespec='seconds')}\t{fold}\tseed{seed}\ttrain\t{detail}\n")


def wait_for_resources(max_wait_s: int = 1800) -> None:
    t0 = time.time()
    while True:
        avail, commit = q15.host_memory_gb()
        gpu = q15.gpu_free_gb()
        if avail >= MIN_AVAIL_GB and commit >= MIN_COMMIT_GB and gpu >= MIN_GPU_FREE_GB:
            say(f"resources ok: {q15.resources()}")
            return
        if time.time() - t0 > max_wait_s:
            say(f"WARNING: still short after {max_wait_s} s, starting anyway: {q15.resources()}")
            return
        say(f"waiting 60 s for resources: {q15.resources()}")
        time.sleep(60)


def run_one(fold: str, seed: int) -> int:
    cmd = [sys.executable, "-I", "-u", str(ROOT / "scripts" / "e16_train.py"), "--fold", fold, "--seed", str(seed)]
    say("run: " + " ".join(cmd[1:]))
    p = subprocess.Popen(cmd, cwd=ROOT)
    while p.poll() is None:
        time.sleep(30)
        if q15.disk_free_gb() < MIN_DISK_GB:
            p.kill()
            p.wait()
            say(f"STOP: disk free {q15.disk_free_gb():.2f} GB < {MIN_DISK_GB} GB; killed {fold} seed {seed}")
            return -999
    return p.returncode


def main() -> int:
    order = [(fold, seed) for seed in SEEDS for fold in FOLDS]
    crashes: dict = {}
    for fold, seed in order:
        final = OUT_ROOT / fold / f"seed{seed}" / "final.pt"
        while not final.exists():
            if now() > DEADLINE:
                say(f"STOP: deadline {DEADLINE.isoformat()} passed with {fold} seed {seed} not done")
                return 2
            if q15.disk_free_gb() < MIN_DISK_GB:
                say(f"STOP: disk free {q15.disk_free_gb():.2f} GB < {MIN_DISK_GB} GB")
                return 3
            wait_for_resources()
            code = run_one(fold, seed)
            if code == -999:
                return 3
            if code == 0 and final.exists():
                say(f"finished {fold} seed {seed}; {q15.resources()}")
                break
            crashes[(fold, seed)] = crashes.get((fold, seed), 0) + 1
            detail = f"exit code {code}; final.pt {'present' if final.exists() else 'missing'}; crash {crashes[(fold, seed)]}"
            log_error(fold, seed, detail)
            say(f"FAILED {fold} seed {seed}: {detail}")
            if crashes[(fold, seed)] >= 2:
                say(f"STOP: {fold} seed {seed} crashed a second time")
                return 4
            time.sleep(60)
        else:
            say(f"skip {fold} seed {seed}: final.pt exists")
    say(f"all {len(order)} E16 models done; {q15.resources()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
