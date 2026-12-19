# robust fit (Huber reweighting, finer subpixel matching, bigger patches) over defocus offset D and step d
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
from concurrent.futures import ProcessPoolExecutor

ap, dx = R.geometry(45)
TERMS = [(0,), (1, 2), (3, 4), (5, 6), (7,), (8, 9)]

def run(job):
    s, k, D, dnm, half, up = job
    rng = np.random.default_rng(1000 + k)
    ab = draws.draw(rng, s); ph = R.film(dx, rng=rng); true = M.to_vec(ab)
    im1 = R.ronch(dict(ab, C1=ab["C1"] + D), phase=ph)
    im2 = R.ronch(dict(ab, C1=ab["C1"] + D + dnm), phase=ph)
    t1, t2, w = M.match(im1, im2, half=half, up=up)
    c, u = M.fit_robust(t1, t2, dnm * 10, w); c[0] -= D * 10
    e = [np.sqrt(sum((c[i] - true[i])**2 for i in t)) / np.sqrt(sum(true[i]**2 for i in t)) for t in TERMS]
    return job, e

if __name__ == "__main__":
    jobs = [(s, k, D, dnm, half, up) for s in (1, 0.1, 0.03, 0.01) for k in range(3)
            for D in (0, 30, 60) for dnm in (5, 15) for half, up in ((16, 10), (24, 50))]
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for job, e in ex.map(run, jobs):
            res.setdefault(job[:1] + job[2:], []).append(e)
    print("size D d patch up | median error over 3 draws: C1 A1 B2 A2 C3 A3")
    for key, es in res.items():
        m = np.median(np.array(es), axis=0) * 100
        print(" ".join(str(x) for x in key), "|", "  ".join(f"{n} {v:5.0f}%" for n, v in zip(["C1", "A1", "B2", "A2", "C3", "A3"], m)))
