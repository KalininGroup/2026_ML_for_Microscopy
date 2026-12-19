"""Training data for the learned speed planner (copilot/control/speed_net.py): recorded lines and the true next line.

    conda run -n microhack python scratches/s1_data.py --out F:/MicroHack_speednet/data [--seeds 24] [--workers 16]

One file per scan: rec (lines, 6, px) float16 as speed_net.channels() builds them, ideal (lines, px) float32 (the
truth, target only), plus class, seed, gain and operating point. Scans: SpeedPlanner in price mode at three
operating points and constant speed at 8 Hz, so the network sees the dwell profiles it will be used with.
Seeds: TRAIN_SEED0 + 1000 * class number + s (speed_net.py); never the test seeds or bench's seeds.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.control import bench, speed as sp                     # noqa: E402
from copilot.control.speed_net import TRAIN_SEED0, channels, dwell_of  # noqa: E402

QS = (0.07, 0.8, 8.0)                                     # price, in units of bench.price_unit


def one(job):
    cls, seed, gain, op, out = job
    path = Path(out) / f"{cls}_{seed}_{gain}_{op}.npz"
    if path.exists():
        return path.name, 0.0
    t0 = time.perf_counter()
    smp = bench.make_sample(cls, seed, gain, (256, 512))
    ctl = sp.ConstantSpeed(8.0) if op == "c8" else sp.SpeedPlanner(price=bench.price_unit(smp) * QS[int(op[1])])
    _, _, acts = bench.run_scan(smp, ctl, keep=True)
    n = smp["ideal"].shape[1]
    rec = np.stack([channels(r, dwell_of(a, n)) for a, r in acts]).astype(np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rec=rec, ideal=smp["ideal"].astype(np.float32), cls=cls, seed=seed, gain=gain, op=op)
    os.replace(tmp, path)
    return path.name, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(cls, TRAIN_SEED0 + 1000 * i + s, g, op, str(a.out)) for s in range(a.seeds)
            for i, cls in enumerate(bench.CLASSES) for g in bench.GAINS for op in ("p0", "p1", "p2", "c8")]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (name, dt) in enumerate(pool.map(one, jobs, chunksize=1)):
            if k % 20 == 0 or k == len(jobs) - 1:
                print(f"{k + 1}/{len(jobs)} {name} {dt:.1f} s, {time.perf_counter() - t0:.0f} s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
