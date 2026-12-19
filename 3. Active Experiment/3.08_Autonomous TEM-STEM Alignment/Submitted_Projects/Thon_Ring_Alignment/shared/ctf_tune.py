"""Parallel evaluation/tuning of shared/ctf_fit.py.  python shared/ctf_tune.py eval SEED [n_per_dose] ; python shared/ctf_tune.py sweep"""
import collections, json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import ctf_fit as F
from ctf_selfscore import CACHE, case_score


def one(args):
    t, hp = args
    F.HP.clear(); F.HP.update(F.HP_DEFAULT); F.HP.update(hp)  # reset: workers are reused across configs
    img = np.load(os.path.join(CACHE, t["file"])).astype(float)
    if os.environ.get("CTF_POISSON", "1") == "1" and t["dose"] != "noise-free":  # tem.set(dose=) adds NO noise (C4 F2): add counts like the organisers
        rng = np.random.default_rng(abs(hash(t["file"])) % 2**32 if False else sum(map(ord, t["file"])))
        img = rng.poisson(img / img.mean() * float(t["dose"])).astype(float)
    p = F.fit(img, t["pixel_A"])
    return t, p, case_score(p, t)


def run(seed, nmax, hp, pool):
    cnt, jobs = collections.Counter(), []
    for t in json.load(open(os.path.join(CACHE, f"truth_{seed}.json"))):
        if cnt[t["dose"]] < nmax:
            cnt[t["dose"]] += 1; jobs.append((t, hp))
    res = pool.map(one, jobs)
    by = collections.defaultdict(list)
    for t, p, s in res:
        by[t["dose"]].append(s)
    out = {k: round(float(np.mean(v)), 1) for k, v in by.items()}; out["mean"] = round(float(np.mean([np.mean(v) for v in by.values()])), 1)
    return out, res


if __name__ == "__main__":
    with Pool(20) as pool:
        if sys.argv[1] == "eval":
            hp = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
            out, res = run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 99, hp, pool)
            print(out)
            for t, p, s in res:
                if s < 50: print("LOW", t["file"], [round(p[k], 1) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")], [round(t[k], 1) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")], round(s))
        else:
            for hp in [{}, {"wk": 1.0}, {"wk": 2.0}, {"kmax": 0.35}, {"kmax": 0.55}, {"kmin": 0.02}, {"kmin": 0.06}, {"clip_hi": 1.5}, {"clip_hi": 8.0}, {"bgsig": 1.5}, {"bgsig": 5.0}]:
                print(hp, run(1, 99, hp, pool)[0], flush=True)
