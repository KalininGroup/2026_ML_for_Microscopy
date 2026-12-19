"""Which settings of the Gaussian process? Compared on practice holes in the development hosts (every second host; the argument thins them further).
python try_gp.py 2    16 images, 96 practice holes"""
import sys, time, collections
import numpy as np
from common import *

CONFS = {"known": {}, "filled": dict(filled=True), "known200": dict(near=200, far=100), "auto": None}
COLS = "nrmse ssim pearson crps calib cov90 ue"


def one(job):
    torch.set_num_threads(1)
    h, k, miss, sc = job; out = {}
    t = time.time(); b = biharmonic(h["x"], miss)
    out["biharm"] = list(metrics(h["x"], b, np.full(b.shape, np.nanstd(h["x"]) * .3), sc).values()) + [time.time() - t]
    for n, c in CONFS.items():
        t = time.time(); m, s = gp(h["x"], miss, targets=sc, **c) if c is not None else gp_auto(h["x"], miss)[:2]
        out[n] = list(metrics(h["x"], m, s, sc).values()) + [time.time() - t]
    return k, h["dataset"], out


if __name__ == "__main__":
    ims = load(); hosts = [i for i in ims if i["kind"] in ("lakes", "blobs", "random_lines")][::2][::int(sys.argv[1])]
    jobs = [j for j in practice(ims, np.random.default_rng(1), hosts) if j[3].sum() > 50]
    R = collections.defaultdict(list)
    for k, d, out in map(one, jobs):
        for n, v in out.items(): R[n, k, d].append(v)
    print(len(hosts), "hosts,", len(jobs), "practice holes; columns", COLS, "seconds")
    for k in KINDS:
        for n in ["biharm", *CONFS]:
            v = [np.mean(R[n, k, d], 0) for d in SETS if R[n, k, d]]
            print(f"{k:15s}{n:8s}", " ".join(f"{q:.4f}" for q in np.mean(v, 0)), "nrmse by set", np.round([x[0] for x in v], 4))
