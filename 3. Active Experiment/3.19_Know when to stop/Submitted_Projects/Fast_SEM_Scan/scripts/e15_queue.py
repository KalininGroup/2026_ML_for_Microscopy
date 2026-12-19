"""E15: train the 9 outer models one at a time (seed 0 for the three folds, then seed 1, then seed 2).

    .venv/Scripts/python.exe -I -u scripts/e15_queue.py

Each model runs in its own child process (scripts/e15_train_extra.py). A model with final.pt is skipped.
Before each run: free disk (stop below 2 GB), available host RAM and commit headroom, free GPU memory
(wait while short, up to 30 minutes, then start anyway and say so). While a run trains, disk is checked
every 30 s. A failed run is logged to logs/e15_queue_errors.log and resumed once from its checkpoint; a
second failure of the same run stops the queue. Training not finished by Wed 16 Dec 12:00 EST stops it.
Stop conditions: logs/e15_choices_before_run.md.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC")
SEEDS = (0, 1, 2)
OUT_ROOT = ROOT / "runs_e15"
ERRORS = ROOT / "logs" / "e15_queue_errors.log"
DEADLINE = dt.datetime(2026, 12, 16, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5)))
MIN_DISK_GB, MIN_AVAIL_GB, MIN_COMMIT_GB, MIN_GPU_FREE_GB = 2.0, 2.0, 6.0, 4.5
GB = 1024 ** 3


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def host_memory_gb() -> tuple[float, float]:
    """(available physical RAM, commit headroom) in GiB."""
    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPhys / GB, s.ullAvailPageFile / GB


def gpu_free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[0]
    used, total = (float(x) for x in out.split(","))
    return (total - used) / 1024


def disk_free_gb() -> float:
    return shutil.disk_usage(ROOT).free / GB


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def say(msg: str) -> None:
    print(f"[e15-queue {now().isoformat(timespec='seconds')}] {msg}", flush=True)


def log_error(fold: str, seed: int, detail: str) -> None:
    ERRORS.parent.mkdir(parents=True, exist_ok=True)
    with ERRORS.open("a", encoding="utf-8") as f:
        f.write(f"{now().isoformat(timespec='seconds')}\t{fold}\tseed{seed}\ttrain\t{detail}\n")


def resources() -> str:
    avail, commit = host_memory_gb()
    return (f"RAM available {avail:.2f} GB, commit headroom {commit:.2f} GB, GPU free {gpu_free_gb():.2f} GB, "
            f"disk free {disk_free_gb():.2f} GB")


def wait_for_resources(max_wait_s: int = 1800) -> None:
    t0 = time.time()
    while True:
        avail, commit = host_memory_gb()
        gpu = gpu_free_gb()
        if avail >= MIN_AVAIL_GB and commit >= MIN_COMMIT_GB and gpu >= MIN_GPU_FREE_GB:
            say(f"resources ok: {resources()}")
            return
        if time.time() - t0 > max_wait_s:
            say(f"WARNING: still short after {max_wait_s} s, starting anyway: {resources()}")
            return
        say(f"waiting 60 s for resources: {resources()}")
        time.sleep(60)


def run_one(fold: str, seed: int) -> int:
    cmd = [sys.executable, "-I", "-u", str(ROOT / "scripts" / "e15_train_extra.py"), "--fold", fold,
           "--seed", str(seed)]
    say("run: " + " ".join(cmd[1:]))
    p = subprocess.Popen(cmd, cwd=ROOT)
    while p.poll() is None:
        time.sleep(30)
        if disk_free_gb() < MIN_DISK_GB:
            p.kill()
            p.wait()
            say(f"STOP: disk free {disk_free_gb():.2f} GB < {MIN_DISK_GB} GB; killed {fold} seed {seed}")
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
            if disk_free_gb() < MIN_DISK_GB:
                say(f"STOP: disk free {disk_free_gb():.2f} GB < {MIN_DISK_GB} GB")
                return 3
            wait_for_resources()
            code = run_one(fold, seed)
            if code == -999:
                return 3
            if code == 0 and final.exists():
                say(f"finished {fold} seed {seed}; {resources()}")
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
    say(f"all {len(order)} E15 models done; {resources()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
