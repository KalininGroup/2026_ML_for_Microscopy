"""Train v4 (jmgerac/night-survey) once per recording day, leaving that whole day out.

    python train_v4_heldout.py            all 7 days, 3 at a time (20 to 25 minutes on 20 threads)
    python train_v4_heldout.py 08-24      one day

Uses v4/ctrl.py's own fit_models(), unchanged. Days are the ones in night/SCORING.md. Models already in
vendor/jmgerac_night-survey/v4/cache are kept.
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from setup_code import setup

HERE = Path(__file__).resolve().parent
V4_ROOT = HERE / "vendor" / "jmgerac_night-survey"
DAYS = {"03-29": (1, 7), "04-03": (8, 13), "08-24": (14, 15), "08-27": (16, 17),
        "10-08": (18, 24), "10-29": (25, 31), "10-31": (32, 40)}
ALL = [f"vol_{i:02d}" for i in range(1, 41)]


def day_of(vol):
    n = int(vol[-2:])
    return next(d for d, (a, b) in DAYS.items() if a <= n <= b)


def train_vols(day):
    return [v for v in ALL if day_of(v) != day]


def one(day):
    import importlib.util
    spec = importlib.util.spec_from_file_location("v4_ctrl", V4_ROOT / "v4" / "ctrl.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    t0 = time.time()
    m.fit_models(train_vols(day))
    print(f"day {day} held out: ready in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    setup()
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        import os
        env = dict(os.environ, OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="6", MKL_NUM_THREADS="6")
        (HERE / "logs").mkdir(exist_ok=True)

        def job(day):
            with open(HERE / "logs" / f"train_v4_{day}.log", "w") as f:
                return day, subprocess.run([sys.executable, __file__, day], env=env, stdout=f, stderr=subprocess.STDOUT).returncode

        with ThreadPoolExecutor(3) as ex:
            for day, rc in ex.map(job, DAYS):
                print(day, "ok" if rc == 0 else f"FAILED ({rc}), see logs/train_v4_{day}.log", flush=True)
