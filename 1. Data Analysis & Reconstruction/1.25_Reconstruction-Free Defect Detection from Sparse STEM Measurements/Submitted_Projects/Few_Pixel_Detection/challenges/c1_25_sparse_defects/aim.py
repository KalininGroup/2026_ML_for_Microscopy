"""Where to measure, instead of how to fill the gaps. 1. A few random pixels (1 %) give the lattice. 2. The beam then visits selenium sites only, the most
telling pixels first, a few at a time. 3. A site is left as soon as the evidence is clear either way (sequential test). 4. The picture of the perfect crystal is
refitted with everything seen. Compared with random pixels: evaluate.py. python aim.py dev|val|test WORKERS"""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from evaluate import PAR, prf
from direct import *
START, STEP, ROUNDS = .01, 4, 9                      # random share of pixels, pixels per visit, visits


def aim(I, i, stop, rounds=ROUNDS, start=START):
    """stop = (a, b): a site is left when its log odds fall below -a (clean) or rise above b (vacancy). Returns sites, log odds, pixels used."""
    M = mask(i, start, 1); x, _, _, l, s = detect(I, M, PAR); alive = np.ones(len(x), bool)
    for r in range(rounds):
        q, d, ok = around(x, 5); d = np.where(ok & ~M[np.clip(q[..., 0], 0, N-1), np.clip(q[..., 1], 0, N-1)], d, 99); k = np.argsort(d, 1)[:, :STEP]; new = q[np.arange(len(x))[:, None], k]; good = (np.take_along_axis(d, k, 1) < 99) & alive[:, None]
        M[new[good][:, 0], new[good][:, 1]] = 1
        if r in (1, rounds - 1):      # refit on a fair sample: site pixels alone would not show the tungsten, so the model keeps the random ones too
            x, _, _, l, s = detect(I, M, PAR); 
            if len(alive) != len(x): alive = np.ones(len(x), bool)
        else:
            Mod = np.zeros((N, N)); q, d, ok = around(x); need = np.zeros((N, N), bool); need[q[..., 0][ok], q[..., 1][ok]] = 1; need &= M; Mod[need] = s["model"](np.argwhere(need)); l = evidence(I, M, x, PAR, Mod)[2]
        alive = (l > -stop[0]) & (l < stop[1])
    return x, l, M.mean()


def one(a):
    i, stop, rounds = a; I, d = load(i); t = time.time(); x, l, used = aim(I, i, stop, rounds); t = time.time() - t; h = match(x, d)
    return i, stop, "aim", l, h, np.where(h >= 0, np.linalg.norm(x - d[np.maximum(h, 0)], axis=1), np.nan), len(d), t, float(used)


ALL = (np.inf, np.inf)
SETTINGS = ((ALL, 1), (ALL, 2), (ALL, 3), (ALL, 9), ((4, 3), 9), ((5, 3), 9), ((6, 3), 9), ((7, 3), 9), ((6, 5), 9), ((8, 5), 9))


if __name__ == "__main__":
    S = dict(zip(("dev", "val", "test"), split()))[sys.argv[1]]; S = S[::3] if sys.argv[1] == "dev" else S; T = ROOT / "outputs/1.25/thresholds_aim.json"; thr = {} if sys.argv[1] == "dev" else json.load(open(T)); out = {}
    for stop, rounds in SETTINGS:
        with Pool(int(sys.argv[2])) as p: R = p.map(one, [(i, stop, rounds) for i in S], chunksize=1)
        k = f"{stop[0]:g},{stop[1]:g}/{rounds}"
        if sys.argv[1] == "dev": thr[k] = prf(R); json.dump(thr, open(T, "w"))
        s = out[k] = dict(prf(R, thr[k]), used=float(np.mean([r[8] for r in R]))); print(f"aim stop {stop} visits {rounds}: pixels {100*s['used']:.2f}% F1 {s['f1']:.3f} P {s['precision']:.3f} R {s['recall']:.3f} AP {s['ap']:.3f} position {s['px']:.2f} px, {s['sec']:.1f} s", flush=True)
        json.dump(out, open(ROOT / f"outputs/1.25/aim_{sys.argv[1]}.json", "w"), default=float)
