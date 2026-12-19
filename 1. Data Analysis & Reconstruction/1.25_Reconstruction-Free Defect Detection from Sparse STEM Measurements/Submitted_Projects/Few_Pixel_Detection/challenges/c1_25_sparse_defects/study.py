"""Three questions on held-out images, with error bars. python study.py dose|drift|slow|all WORKERS  -> outputs/1.25/study_rows_*.json
dose    the aimed second pass against one pass that spends the same dose evenly (random pixels, even pixels, a fast scan of every pixel) or on visits to random places
drift   sudden shift between the passes, steady drift, and random error of the beam, with and without correction
slow    steady drift when every jump of the beam takes 1 ms instead of 0.1 ms
Decision limits come from 20 development images, one per method and setting WITHOUT drift; the 30 test images are only scored. Drift runs keep the limit of the still sample."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from scan import *

SHARES = (.02, .035, .05, .1, .15, .25, .35, .5, .7, 1.)
ANGLES = (0., 2.1, 4.2)                                      # direction of shift or drift, one per seed (radians)
vec = lambda r, s: (float(r * np.cos(ANGLES[s % 3] + .3)), float(r * np.sin(ANGLES[s % 3] + .3)))
ROUNDS_CURVE = (1, 2, 3, 9)


def jobs(what):
    J = []
    if what in ("dose", "all"):
        for s in range(5): J.append(("aimed", 0, s))
        for s in range(3):
            J += [(f"uniform-{h}", q, s) for h in ("random", "even", "fast") for q in SHARES if q < 1] + [("visits to random places", q, s) for q in (2, 9)] + [("aimed, no early stop", q, s) for q in ROUNDS_CURVE]
        J.append(("full", 1., 0))
    if what in ("drift", "all"):
        for s in range(3):
            J += [(f"step {m}", pm, s) for m in ("corrected", "blind") for pm in (0, 10, 20, 30, 40, 60, 80, 100, 130, 160) if pm or m == "corrected"]
            J += [(f"rate {m}", pm, s) for m in ("corrected", "blind") for pm in (5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300, 530)]
            J += [("jitter", pm, s) for pm in (10, 20, 30, 40, 60, 80)]
    if what in ("slow", "all"): J += [(f"slow-jump rate {m}", pm, s) for s in range(3) for m in ("corrected", "blind") for pm in (2, 5, 10, 15, 20, 35)]
    return J


def run(a):
    (name, q, s), i = a; I, d = load(i); t = time.time(); atoms = None
    try:
        if name.startswith("uniform") or name == "full":
            J, M, par = uniform(I, q, s * 1000 + i, name.split("-")[1] if name != "full" else "random"); o = detect(J, M, par); x, l = o[0], o[3]; share = q if name.endswith("fast") else M.mean(); atoms = share; sec = M.sum() * 20e-6 * (q if name.endswith("fast") else 1); land = 0.
        else:
            b = Beam()
            if name.startswith("step"): b = Beam(step=vec(q / PM, s), track="corrected" in name)
            if name.startswith("rate"): b = Beam(rate=vec(q / PM, s), track="corrected" in name)
            if name.startswith("slow"): b = Beam(rate=vec(q / PM, s), track="corrected" in name, jump=1e-3)
            if name == "jitter": b = Beam(jitter=q / PM)
            k = dict(stop=(np.inf, np.inf), rounds=q) if name == "aimed, no early stop" else dict(where="random", stop=(np.inf, np.inf), rounds=q) if name == "visits to random places" else {}
            o = two_pass(I, s * 1000 + i, b, **k); x, l, share, sec, land = o["x"], o["l"], o["share"], o["seconds"], o["landing"]; e = spots(o["hit"]); y = np.clip(x, 0, N - 1); atoms = float(at(e, y - o["early"](y)).mean()); d = d + o["early"](d)
        h = match(x, d); er = None
    except Exception as ex: l, h, share, sec, land, er = np.zeros(0), np.zeros(0, int), 0., 0., 0., f"{type(ex).__name__} {ex}"
    k = l > -12; return dict(name=name, q=q, seed=s, image=int(i), n=len(d), l=l[k].round(3).tolist(), hit=(h[k] >= 0).astype(int).tolist(), share=float(share), atoms=float(atoms or 0), sec=float(sec), land=float(land), error=er, cpu=time.time() - t)


if __name__ == "__main__":
    what, W = sys.argv[1], int(sys.argv[2]); dev, _, test = split(); t = time.time(); J = jobs(what)
    tune = [j for j in J if (j[0].split()[0] not in ("step", "rate", "jitter", "slow-jump") or j[:2] == ("step corrected", 0)) and j[2] < 2] + ([("aimed", 0, 0), ("aimed", 0, 1)] if what == "drift" else [])
    for part, S, K in (("dev", dev[::3], tune), ("test", test, J)):
        A = [(j, int(i)) for j in K for i in S]; R = []
        with Pool(W) as p:
            for r in p.imap_unordered(run, A, chunksize=2):
                R.append(r)
                if len(R) % 300 == 0: print(part, len(R), "of", len(A), "%.0f s" % (time.time() - t), flush=True)
        bad = [r["error"] for r in R if r["error"]]; print(part, "runs", len(R), "failed", len(bad), bad[:3], flush=True); json.dump(R, open(ROOT / f"outputs/1.25/study_rows_{what}_{part}.json", "w"))
