"""Planted-truth set: same public recipe as the organisers' pseudo_set.main, with our own seed. Never uses dev or test."""
import sys, pickle, numpy as np
from multiprocessing import Pool
from cascade_hunters.io import theory_index, load_theory
from cascade_hunters.forward import PROFILES, LEVELS, params_for, make_pseudo, Grid
IDX = theory_index()
def one(a):
    k, level, prof, seed = a
    r0 = np.random.default_rng(seed); row = IDX[r0.integers(len(IDX))]
    r = np.random.default_rng(int(r0.integers(2**31)))
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(row["name"]), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    return dict(id=f"s{k:05d}", level=level, profile=prof, cascade=row["name"], theta=row["theta"], eps=row["eps"], w0w1=row["w0w1"],
                bias=pe["bias"].astype("f4"), gate=pe["gate"].astype("f4"), didv=pe["didv"].astype("f4"), params=p)
if __name__ == "__main__":
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    jobs = [(i*3+j, lv, list(PROFILES)[i % 4], seed*10_000_000 + i*3+j) for i in range(n) for j, lv in enumerate(LEVELS)]
    with Pool(18) as pool: res = pool.map(one, jobs, chunksize=8)
    pickle.dump(res, open(out, "wb")); print(len(res), "items")
