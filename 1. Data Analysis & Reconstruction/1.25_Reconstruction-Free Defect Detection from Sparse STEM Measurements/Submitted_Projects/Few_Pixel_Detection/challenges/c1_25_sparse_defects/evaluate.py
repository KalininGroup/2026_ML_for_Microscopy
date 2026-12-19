"""Same observed pixels, three ways. python evaluate.py dev|val|test WORKERS
direct      evidence at each selenium site from the observed pixels only (direct.py)
linear      completed by linear interpolation, then the same site detector on the completed image, as if every pixel had been measured
nearest     the same with the nearest observed pixel
Thresholds: chosen per method and fraction on the development images, stored in outputs/1.25/thresholds.json, then fixed."""
import json, pathlib, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from direct import *
PAR = json.load(open(pathlib.Path(__file__).resolve().parent / "results/par.json")); FR = (1., .5, .25, .1, .05, .02, .01, .005); FULL = np.ones((N, N), bool)


def fill(I, M, how):
    if M.all(): return I
    p = np.argwhere(M); g = np.stack(np.mgrid[:N, :N], -1).reshape(-1, 2); near = NearestNDInterpolator(p, I[M])
    if how == "nearest": return near(g).reshape(N, N)
    z = LinearNDInterpolator(p, I[M])(g); k = np.isnan(z); z[k] = near(g[k]); return z.reshape(N, N)


def one(a):
    i, f, how = a; I, d = load(i); M = mask(i, f); t = time.time()
    try:
        if how == "direct": x, _, e, l, _ = detect(I, M, PAR); info = float(np.median(e))
        else:
            J = fill(I, M, "nearest" if how == "nearest" else "linear"); info = None
            x, _, _, l, _ = detect(J, FULL, PAR)
    except Exception as ex: return i, f, how, np.zeros(0), np.zeros(0, int), np.zeros(0), len(d), time.time() - t, f"{type(ex).__name__}"
    t = time.time() - t; h = match(x, d); return i, f, how, l, h, np.where(h >= 0, np.linalg.norm(x - d[np.maximum(h, 0)], axis=1), np.nan), len(d), t, info


def prf(R, thr=None):
    """Pooled over images. The match is one to one over all candidates, so a candidate above threshold matched to a defect is a hit."""
    l = np.concatenate([r[3] for r in R]); h = np.concatenate([r[4] for r in R]) >= 0; e = np.concatenate([r[5] for r in R]); n = sum(r[6] for r in R); o = np.argsort(-l); tp = np.cumsum(h[o]); P = tp / np.arange(1, len(o) + 1); Q = tp / n; F = 2 * P * Q / np.maximum(P + Q, 1e-9)
    if thr is None: return float(l[o][F.argmax()])
    k = l >= thr; a = (h & k).sum(); p, q = a / max(k.sum(), 1), a / n; return dict(precision=p, recall=q, f1=2 * p * q / max(p + q, 1e-9), best_f1=F.max(), ap=float((P * h[o]).sum() / n), px=float(np.nanmedian(e[h & k])) if a else np.nan, sec=np.median([r[7] for r in R]))


if __name__ == "__main__":
    S = dict(zip(("dev", "val", "test"), split()))[sys.argv[1]]; W = int(sys.argv[2]); S = S[::3] if sys.argv[1] == "dev" else S; T = ROOT / "outputs/1.25/thresholds.json"; thr = {} if sys.argv[1] == "dev" else json.load(open(T)); out = {}
    for how in ("direct", "linear", "nearest"):
        for f in FR:
            with Pool(W) as p: R = p.map(one, [(i, f, how) for i in S], chunksize=1)
            bad = [r[8] for r in R if isinstance(r[8], str)]; k = f"{how}/{f}"
            if sys.argv[1] == "dev": thr[k] = prf(R); json.dump(thr, open(T, "w"))
            s = out[k] = prf(R, thr[k]); info = [r[8] for r in R if isinstance(r[8], float)]
            print(f"{how:8s} {100*f:5.1f}% F1 {s['f1']:.3f} P {s['precision']:.3f} R {s['recall']:.3f} AP {s['ap']:.3f} position {s['px']:.2f} px, {s['sec']:.2f} s", f"shadow error {np.median(info):.2f}" if info else "", bad[:2] if bad else "", flush=True)
            json.dump(out, open(ROOT / f"outputs/1.25/eval_{sys.argv[1]}.json", "w"), default=float)
