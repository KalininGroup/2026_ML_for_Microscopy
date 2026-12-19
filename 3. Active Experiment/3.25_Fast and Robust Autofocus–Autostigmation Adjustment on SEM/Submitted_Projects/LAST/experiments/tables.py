"""Build per-volume feature tables over recorded lattice plus the rendered 2-step margin.
A table is a cache of features(frame) for the deterministic simulator frame at each offset."""

import argparse
import hashlib
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sem_fastgym.simulator import SEMSimulator

from last import features as afasfeat
from last.setup import verify_installed_source


def build(job):
    root, vid, out = job
    cv2.setNumThreads(1)
    t = time.perf_counter()
    sim = SEMSimulator(root, volume_id=vid, open_world_margin=2, seed=17)
    gi = sim._get_grid_images(vid)
    sim.reset(volume_id=vid, start=(0, 0, 0), seed=17)
    h = gi.half
    pos, feats, rec, hashes = [], [], [], []
    for p in itertools.product(*[range(-h[a] - 2, h[a] + 3) for a in range(3)]):
        img = sim._render_at(p)
        pos.append(p)
        rec.append(gi.inside(p))
        feats.append(afasfeat.features(img))
        hashes.append(hashlib.sha256(img.tobytes()).hexdigest()[:16])
    np.savez_compressed(
        Path(out) / f"{vid}.npz",
        pos=np.array(pos, np.int8),
        feats=np.array(feats),
        recorded=np.array(rec),
        half=np.array(h),
        hashes=np.array(hashes),
    )
    return vid, len(pos), time.perf_counter() - t


if __name__ == "__main__":
    verify_installed_source()
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("vols", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [
        (a.root, v, a.out) for v in a.vols if not (Path(a.out) / f"{v}.npz").exists()
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(build, jobs):
            print(*r, flush=True)
