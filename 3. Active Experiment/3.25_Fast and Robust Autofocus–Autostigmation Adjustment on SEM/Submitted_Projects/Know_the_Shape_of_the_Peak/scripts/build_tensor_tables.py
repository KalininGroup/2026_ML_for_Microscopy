"""Per-volume tables of the gradient structure tensor of every micrograph, including the margin.

For each lattice position (recorded volume plus ``--margin`` synthetic steps, rendered by the
kit's beam model exactly as its benchmark does) this stores a = <gx gx>, b = <gx gy>, c = <gy gy>
of the image smoothed with sigma 2: the same quantities the kit's ``steer_lmin`` takes the smaller
eigenvalue of. The eigenvalues give sharpness in the weakest and strongest direction, the
eigenvectors the direction of the blur.

Run from the repo root (CPU, about 5 min with 32 workers):
  python scripts/build_tensor_tables.py --workers 32
Writes data/derived/tensor_tables/<volume>.npz (git-ignored).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sem_fastgym.oob_synth import GridImages, GridSynth, load_fit

from semafas.peak_controller import tensor

KIT = Path("external/SEM-FASTGym")


def build(job) -> str:
    dataset, gid, out, margin, fit_cache = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    images = GridImages(dataset, gid)
    synth = GridSynth(images, load_fit(images, fit_cache, exclude_outer=False))
    shape = tuple(s + 2 * margin for s in images.size)
    table = np.empty(shape + (3,), np.float64)
    for idx in np.ndindex(shape):
        frame, _ = synth.frame(tuple(i - margin - c for i, c in zip(idx, images.center, strict=True)))
        table[idx] = tensor(frame)
    tmp = out / f"{gid}.tmp.npz"
    np.savez_compressed(tmp, tensor=table, margin=margin, opt=np.array(images.center) + margin)
    tmp.replace(out / f"{gid}.npz")
    return gid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=int, default=3)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("data/derived/tensor_tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = KIT / "data/sem_fastgym_v1"
    volumes = sorted(p.name for p in dataset.iterdir() if p.is_dir() and p.name.startswith("vol_"))
    jobs = [(dataset, v, args.out, args.margin, KIT / "outputs/oob_fit_cache") for v in volumes
            if not (args.out / f"{v}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for gid in pool.map(build, jobs):
            print("done", gid, flush=True)


if __name__ == "__main__":
    main()
