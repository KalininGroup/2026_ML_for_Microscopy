"""Post-hoc stress test (synthetic, estimated): does the expert setting stay the steer_lmin_s2 maximum
when every recorded frame gets additive Gaussian detector noise? Descriptive, all 40 volumes, recorded
lattice only. Noise sigma in 8-bit gray levels; one fixed noise draw per frame (seed from position)."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sem_fastgym.features import steer_lmin
from sem_fastgym.simulator import SEMSimulator

from last.setup import verify_installed_source

SIG = (0, 4, 8, 16, 32)


def job(a):
    root, vid = a
    cv2.setNumThreads(1)
    sim = SEMSimulator(root, volume_id=vid, open_world_margin=2, seed=17)
    gi = sim._get_grid_images(vid)
    offs = gi.offsets()
    out = {}
    for s in SIG:
        vals = []
        for i, p in enumerate(offs):
            img = gi.image(p).astype(np.float32)
            if s:
                img = np.clip(
                    img + np.random.default_rng(1000 * i + s).normal(0, s, img.shape),
                    0,
                    255,
                )
            vals.append(steer_lmin(img.astype(np.uint8), 2.0))
        vals = np.array(vals)
        e = offs.index((0, 0, 0))
        out[s] = dict(
            argmax_is_expert=bool(offs[int(vals.argmax())] == (0, 0, 0)),
            n_sharper=int((vals > vals[e]).sum()),
            margin=float(
                np.log(vals[e])
                - np.log(
                    np.sort(vals)[-2]
                    if offs[int(vals.argmax())] == (0, 0, 0)
                    else vals.max()
                )
            ),
        )
    return vid, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    verify_installed_source()
    jobs = [
        (root, p.name)
        for root in args.roots
        for p in sorted(root.glob("vol_*"))
        if p.is_dir()
    ]
    if len(jobs) != 40 or len({volume for _, volume in jobs}) != 40:
        parser.error("Provide exactly the 40 distinct recorded volumes")
    res = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for vid, o in pool.map(job, jobs):
            res[vid] = o
            print(
                vid,
                {s: (o[s]["argmax_is_expert"], o[s]["n_sharper"]) for s in SIG},
                flush=True,
            )
    summ = {s: sum(res[v][s]["argmax_is_expert"] for v in res) for s in SIG}
    print("volumes where expert is lmin argmax, by noise sigma:", summ)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(dict(sigma=SIG, summary=summ, per_volume=res), output, indent=2)
