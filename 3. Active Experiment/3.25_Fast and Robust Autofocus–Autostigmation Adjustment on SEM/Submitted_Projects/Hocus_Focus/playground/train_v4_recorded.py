"""Train v4 (jmgerac/night-survey) per held-out recording day on recorded images only, as Kohen's head-to-head did
(koandgo/untrained-search 3a85fc5, untrained_search/code/v4_fair.py, points 1 and 2):

  1. the simulated frames outside each grid are set to missing in every feature table, for training;
  2. the jump model is trained only on starts whose six probes are all recorded.

Everything else is v4/ctrl.py's own fit_models(), unchanged. Models go to vendor/jmgerac_night-survey/v4/cache_recorded,
never to the normal cache, so the simulated-image models stay as they were.

    python train_v4_recorded.py            all 7 days at once, 3 threads each
    python train_v4_recorded.py 08-24      one day
"""
import importlib.util
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_v4_heldout import DAYS, V4_ROOT, train_vols

HERE = Path(__file__).resolve().parent
CACHE_RO = V4_ROOT / "v4" / "cache_recorded"


def load_recorded_v4():
    """v4/ctrl.py with Kohen's two training changes, reading and writing only CACHE_RO. Call in a process of its own."""
    import numpy as np
    sys.path[:0] = [str(V4_ROOT)]
    import env
    init = env.Table.__init__

    def table_init(self, vid):
        init(self, vid)
        self.F = self.F.copy()
        self.F[~self.recorded] = np.nan

    env.Table.__init__ = table_init
    spec = importlib.util.spec_from_file_location("v4_ctrl", V4_ROOT / "v4" / "ctrl.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.LOOK = {"models": [CACHE_RO], "dir_all": [CACHE_RO]}
    jump_data = m.V3.jump_data

    def jump_data_recorded(vols):
        X, Y = jump_data(vols)
        ok = np.isfinite(X).all(1)
        return X[ok], Y[ok]

    m.V3.jump_data = jump_data_recorded
    return m


def one(day):
    m = load_recorded_v4()
    t0 = time.time()
    m.fit_models(train_vols(day), out=CACHE_RO)
    print(f"day {day} held out, recorded only: ready in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    from setup_code import setup
    setup()
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        env = dict(os.environ, OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
        (HERE / "logs").mkdir(exist_ok=True)

        def job(day):
            with open(HERE / "logs" / f"train_v4_recorded_{day}.log", "w") as f:
                return day, subprocess.run([sys.executable, __file__, day], env=env, stdout=f, stderr=subprocess.STDOUT).returncode

        with ThreadPoolExecutor(len(DAYS)) as ex:
            for day, rc in ex.map(job, DAYS):
                print(day, "ok" if rc == 0 else f"FAILED ({rc}), see logs/train_v4_recorded_{day}.log", flush=True)
