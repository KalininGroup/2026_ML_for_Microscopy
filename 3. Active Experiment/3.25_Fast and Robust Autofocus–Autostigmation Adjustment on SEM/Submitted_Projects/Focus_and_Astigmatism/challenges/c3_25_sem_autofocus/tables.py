"""Binned spectra of every image the simulator can return (recorded volume + its 2-step synthetic margin), for fast replay.
python tables.py WORKERS"""
import itertools, os, sys
from multiprocessing import Pool
import numpy as np
from sem_fastgym import SEMSimulator
from spectra import binned, NR, NA

ROOT, OUT, M = "../../data/3.25/x", "../../outputs/3.25/tables", 2


def one(v):
    f = f"{OUT}/{v}.npz"
    if os.path.exists(f):
        return v
    sim = SEMSimulator(ROOT, volume_id=v)
    sim.reset()
    g = sim._grid_images
    n = [2 * (h + M) + 1 for h in g.half]
    P, real = np.zeros((*n, NR * NA), np.float32), np.zeros(n, bool)
    for i in itertools.product(*map(range, n)):
        d = tuple(int(a - h - M) for a, h in zip(i, g.half))
        P[i], real[i] = binned(sim._render_at(d)), g.inside(d)
    np.savez(f, P=P, real=real, half=g.half)
    return v


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(int(sys.argv[1])) as p:
        for v in p.imap_unordered(one, [f"vol_{k:02d}" for k in range(1, 41)]):
            print(v, flush=True)
    print("TABLES DONE")
