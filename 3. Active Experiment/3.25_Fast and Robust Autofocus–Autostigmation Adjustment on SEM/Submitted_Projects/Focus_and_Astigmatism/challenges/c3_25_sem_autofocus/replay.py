"""Cross-validated replay on the tables (same rules as evaluate_controller): python replay.py STARTS_PER_VOLUME WORKERS key=value ..."""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from focus import Knowledge, control, reduce
VOL = [f"vol_{k:02d}" for k in range(1, 41)]
folds = json.load(open("../../ext/SEM-FASTGym/configs/folds_cv5.json"))["folds"]
beam = json.load(open("../../outputs/3.25/beam_gauss.json"))
tab = {v: dict(np.load(f"../../outputs/3.25/tables/{v}.npz")) for v in VOL}
bad = [v for v in VOL if not (.3 < beam[v][0] < 12 and .1 < beam[v][1] < 8)]  # fits that diverged
know = {v: None for v in VOL}
for f in folds:
    k = Knowledge([v for v in VOL if v not in f["val"] and v not in bad], tab, beam)
    for v in f["val"]: know[v] = k


class Left(Exception): pass


def one(a):
    v, s, kw = a; t = tab[v]; h = t["half"]; seen = []
    def look(p):
        d = np.array(s) + p
        seen.append(d)
        if (np.abs(d) > h + 2).any(): raise Left
        return reduce(t["P"][tuple(d + h + 2)])
    t0 = time.time()
    try:
        b, n, F = control(look, know[v], np.random.default_rng(abs(hash((v, s))) % 2 ** 32), **kw)
        e = np.abs(np.array(s) + b).sum()
    except Left:
        n, e = len(seen), 99
    real = np.mean([(np.abs(d) <= h).all() for d in seen])
    return v, s, n, int(e), real, time.time() - t0


if __name__ == "__main__":
    m, w = int(sys.argv[1]), int(sys.argv[2]); kw = {k: float(x) for k, x in (a.split("=") for a in sys.argv[3:])}
    r = np.random.default_rng(5); jobs = []
    for v in VOL:
        d = np.argwhere(tab[v]["real"]) - tab[v]["half"] - 2
        jobs += [(v, tuple(int(a) for a in q), kw) for q in d[r.permutation(len(d))[:m]]]
    with Pool(w) as p:
        R = p.map(one, jobs, chunksize=2)
    n, e = np.array([q[2] for q in R]), np.array([q[3] for q in R])
    if len(sys.argv) == 3: print("bad", bad)
    print(kw, "exact %.3f within1 %.3f left %.3f images %.2f | real images %.2f | cpu s/episode %.2f" % ((e == 0).mean(), (e <= 1).mean(), (e == 99).mean(), n.mean(), np.mean([q[4] for q in R]), np.mean([q[5] for q in R])))
    print("by volume", " ".join(f"{v[4:]}:{np.mean([q[3] == 0 for q in R if q[0] == v]):.2f}/{np.mean([q[2] for q in R if q[0] == v]):.0f}" for v in VOL))
