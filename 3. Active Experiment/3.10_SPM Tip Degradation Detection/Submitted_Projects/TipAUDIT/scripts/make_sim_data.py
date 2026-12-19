"""Generate labelled training scans with the organizers' simulator.

    .\\py.cmd scripts\\make_sim_data.py --n 3000 --name train
    .\\py.cmd scripts\\make_sim_data.py --n 400 --name holdout --seed 777
    .\\py.cmd scripts\\make_sim_data.py --n 1500 --name trainx --seed 31 --scenes extra
    .\\py.cmd scripts\\make_sim_data.py --n 200 --name holdoutx --seed 778 --scenes extra

Each sample is a strip of LINES scan lines by 1024 columns, drawn exactly like the
public data (same surface generator, tip sampler, confounders and line rate), but with
the onset placed inside the strip. --scenes extra swaps the six analytic scene types for
the procedural look-alikes of the other public sources (tipdet/scenes.py). The quickstart notebook explicitly allows using the
simulator for training data.

Besides trace and retrace, each strip stores per line:
    dmax    largest noise-free height difference to the same line imaged with the
            healthy tip (nm). dmax > 0.3 nm is the organizers' "observable" criterion.
    radius  effective tip radius (nm)
Output: data/sim/<name>_x.npy (N, 2, LINES, 1024) float32 and data/sim/<name>_meta.npz.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.scenes import EXTRA_KINDS, extra_surface
from simulator.surfaces import SURFACE_KINDS, generate_surface
from simulator.tips import CLASSES, TipState, radius_per_line, sample_tip_schedule, tip_schedule
from simulator.twin import dilate_rows, sample_confounders, sample_line_rate_hz, simulate_scan

LINES, COLUMNS = 320, 1024
MARGIN = 40            # lines at the top and bottom that never hold the onset
CLASS_WEIGHTS = (0.28, 0.18, 0.18, 0.18, 0.18)   # clean is over-sampled: false alarms matter
KIND_SETS = {"analytic": (SURFACE_KINDS, generate_surface), "extra": (EXTRA_KINDS, extra_surface)}


def make_one(job):
    index, base_seed, out_path, scenes = job
    kinds, generate = KIND_SETS[scenes]
    rng = np.random.default_rng([base_seed, index])
    kind = kinds[int(rng.integers(len(kinds)))]
    pixel = (1.0, 5.0)[int(rng.integers(2))]
    cls = int(rng.choice(len(CLASSES), p=CLASS_WEIGHTS))
    seeds = [int(s) for s in rng.integers(0, 2 ** 62, size=4)]
    surface = generate(kind, seed=seeds[0], shape=(LINES, COLUMNS), pixel_size_nm=pixel)
    # Tip parameters come from the official sampler for a 1024-line scan (so blunting
    # rates match the real data); only the onset is moved into the strip.
    _, meta = sample_tip_schedule(CLASSES[cls], seed=seeds[1], pixel_size_nm=pixel, n_lines=1024)
    onset = int(rng.integers(MARGIN, LINES - MARGIN)) if cls else -1
    schedule = tip_schedule(CLASSES[cls], onset, n_lines=LINES, **meta["tip_params"])
    confounders = sample_confounders(seeds[2])
    rate = sample_line_rate_hz(seeds[3], pixel)
    scan = simulate_scan(surface, schedule, pixel, seed=seeds[3], confounders=confounders,
                         line_rate_hz=rate)
    if cls:
        healthy = dilate_rows(surface, [TipState()] * LINES, pixel)
        dmax = np.abs(scan["ideal"].astype(np.float64) - healthy).max(axis=1)
    else:
        dmax = np.zeros(LINES)
    x = np.load(out_path, mmap_mode="r+")
    x[index, 0] = scan["height_trace"]
    x[index, 1] = scan["height_retrace"]
    x.flush()
    return {"index": index, "kind": kinds.index(kind), "pixel": pixel, "cls": cls,
            "onset": onset, "dmax": dmax.astype(np.float32),
            "radius": np.asarray(radius_per_line(schedule), dtype=np.float32)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--name", default="train")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--scenes", choices=sorted(KIND_SETS), default="analytic")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    out_dir = paths.REPO / "data" / "sim"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_path = out_dir / f"{args.name}_x.npy"
    np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32,
                              shape=(args.n, 2, LINES, COLUMNS)).flush()
    started = time.perf_counter()
    jobs = [(i, args.seed, str(x_path), args.scenes) for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(make_one, jobs, chunksize=8))
    np.savez_compressed(
        out_dir / f"{args.name}_meta.npz",
        kind=np.array([r["kind"] for r in rows]), pixel=np.array([r["pixel"] for r in rows]),
        cls=np.array([r["cls"] for r in rows]), onset=np.array([r["onset"] for r in rows]),
        dmax=np.array([r["dmax"] for r in rows]), radius=np.array([r["radius"] for r in rows]),
        kinds=np.array(KIND_SETS[args.scenes][0]), seed=args.seed)
    print(f"{args.n} strips in {time.perf_counter() - started:.0f} s -> {x_path}")
    cls = np.array([r["cls"] for r in rows])
    print("class counts:", np.bincount(cls, minlength=5).tolist())


if __name__ == "__main__":
    main()
