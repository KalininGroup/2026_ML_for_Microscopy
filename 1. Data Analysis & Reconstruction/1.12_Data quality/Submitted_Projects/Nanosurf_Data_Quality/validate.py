"""All tests of Q. Fresh random seeds, not used while designing the score. Writes results/validation.json."""
import json, os, sys, multiprocessing as mp, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, shift
from scipy.stats import spearmanr
import twin, afmq, afmq_v1
from baselines import all_scores
SEED0 = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000; NP = int(os.environ.get("NP", 5))

def make(i):
    """Random surface, tip, noise and artifacts. Even: second-order loop. Odd: first-order loop as in the real scans."""
    sd = SEED0 + i; r = np.random.default_rng(sd); kw = {}
    for k, m in (("jumps", .3), ("fringe", .3), ("hum", .3)):
        if r.random() < .25: kw[k] = r.uniform(0, m)
    z = twin.surface(sd, rq=r.uniform(.2, .4), corr=r.uniform(5, 10)); g = r.uniform(.5, 2.4)
    if i % 2: kw["blur"] = np.exp(r.uniform(np.log(5), np.log(40)))
    f, b = twin.scan(z, R=r.uniform(4, 15), gain=g, noise=10 ** r.uniform(-2, -.5), pink=10 ** r.uniform(-2, -.7), hyst=r.integers(0, 2), seed=sd, **kw)
    return f, b, z, dict(art=len(set(kw) - {"blur"}) > 0 or (i % 2 == 0 and g > 2), loop=i % 2, kinds=sorted(set(kw) - {"blur"}))

def one(i):
    f, b, z, info = make(i); return dict(s=all_scores(f, b, 1000)[0], t=twin.truth(f, z), **info)

def tricks(f, b):
    """Changes that do not make the image truer, each at several strengths."""
    G, G1 = gaussian_filter, gaussian_filter1d; R = np.random.default_rng(1); n = f.shape[1]; s = np.sin(2 * np.pi * (np.arange(n) / 18 + np.arange(len(f))[:, None] / 300)); p = G1(R.standard_normal(n), 2); p /= p.std()
    T = {"smooth along lines": [(G1(f, v, axis=1), G1(b, v, axis=1)) for v in (1, 2, 4)], "smooth across lines": [(G1(f, v, axis=0), G1(b, v, axis=0)) for v in (1, 2, 4)],
         "smooth in 2D": [(G(f, v), G(b, v)) for v in (1, 2, 4)], "interference fringes": [(f + v * s, b + v * s) for v in (.05, .1, .2, .4)], "same profile on every line": [(f + v * p, b + v * p) for v in (.1, .2, .3)],
         "copy forward to backward": [(f, f + v * R.standard_normal(f.shape)) for v in (0, .01, .02)], "mix the two passes": [((1 - v) * f + v * b, (1 - v) * b + v * f) for v in (.1, .3, .5)]}
    T["damaged lines"] = []
    for v in (.05, .1, .2, .3, .4, .5, .6):
        F, B = f.copy(), b.copy()
        for i in np.where(R.random(len(f)) < v)[0]: q = R.normal(0, 1.5, n // 50 + 1).repeat(50)[:n]; F[i] += q; B[i] += q
        T["damaged lines"].append((F, B))
    return T

def game(i):
    z = twin.surface(SEED0 + 2000 + i); f, b = twin.scan(z, blur=11, noise=.06, pink=.05, seed=SEED0 + 2000 + i, hyst=0); out = {}
    def ev(F, B): s, r = all_scores(F, B, 1000); return dict(s, **twin.truth(F, z), warned=bool(r["warnings"]))
    out["honest"] = [ev(f, b)]
    for k, v in tricks(f, b).items(): out[k] = [ev(*p) for p in v]
    k = "slow feedback"; out[k] = [ev(*twin.scan(z, blur=L, noise=.06, pink=.05, seed=SEED0 + 2000 + i, hyst=0)) for L in (20, 40, 80)]
    k = "double tip"; out[k] = [ev(*twin.scan(z, blur=11, noise=.06, pink=.05, seed=SEED0 + 2000 + i, hyst=0, double=d)) for d in ((20, 0, .1), (0, 20, .1), (14, 14, .3), (20, 0, .6))]
    return out

def tune(i):
    z = twin.surface(SEED0 + 3000 + i); G = np.arange(.3, 2.45, .15); S = []
    for g in G: f, b = twin.scan(z, gain=g, noise=(.03, .06, .12, .2)[i % 4], seed=SEED0 + 3000 + i); S.append(dict(all_scores(f, b, 1000)[0], **twin.truth(f, z)))
    return S

def register(a, b, p0=None, w=30):
    """Sub-pixel shift of b onto a (rows, cols) by cross-correlation peak."""
    W = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])); X = np.fft.fft2(a * W) * np.fft.fft2(b * W).conj()
    c = np.fft.ifft2(X).real; k = np.unravel_index(c.argmax(), c.shape); out = []
    for ax in (0, 1):
        n = c.shape[ax]; g = lambda q: c[(k[0] + q) % c.shape[0], k[1]] if ax == 0 else c[k[0], (k[1] + q) % c.shape[1]]
        y0, y1, y2 = g(-1), g(0), g(1); out.append((k[ax] + n // 2) % n - n // 2 + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))
    return out, c.max() / np.sqrt(((a * W) ** 2).sum() * ((b * W) ** 2).sum())
def repeat_real(a, b):
    """afmq 'real' term with the backward scan replaced by another scan; registered in blocks to follow drift."""
    (dy, dx), c = register(a, b)
    if c < .15: return None
    b = shift(b, (dy, dx), order=3, mode="constant", cval=np.nan); ok = ~np.isnan(b).all(1); x = np.where(~np.isnan(b[ok]).any(0))[0]
    a, b = a[ok][:, x[0]:x[-1] + 1], b[ok][:, x[0]:x[-1] + 1]; A, Bk = [], []
    for i in range(0, len(a) - 59, 60):
        (ey, ex), _ = register(a[i:i + 60], b[i:i + 60])
        if abs(ey) > 4 or abs(ex) > 4: continue
        A.append(a[i + 5:i + 55]); Bk.append(shift(b[i:i + 60], (ey, ex), order=3, mode="nearest")[5:55])
    a, b = np.concatenate(A), np.concatenate(Bk); s = afmq_v1._core(afmq.flatten(a), afmq.flatten(b), a.shape[1] * 2.0)
    return s["real"], len(a), a.shape[1]

def real_tests():
    d = np.load("data/silicon.npz"); M = json.loads(str(d["meta"])); F, B = d["topo_for"], d["topo_bac"]; S = [dict(afmq.score(f, b, 1000), name=m["name"]) for f, b, m in zip(F, B, M)]; P = []; dropped = 0
    for i in range(len(M)):
        for j in range(i + 1, len(M)):
            if M[i]["name"].split("_")[0] == M[j]["name"].split("_")[0] and M[i]["item_name"] == M[j]["item_name"]:
                q = repeat_real(afmq.flatten(F[i]), afmq.flatten(F[j]))
                if not q or q[1] < 200 or q[2] < 300: dropped += 1; continue              # another spot (other day), or too little overlap
                e, l = sorted((i, j), key=lambda k: M[k]["created"])                       # predict from the EARLIER scan only
                P.append(dict(i=e, j=l, probe=M[i]["name"].split("_")[0], pred=S[e]["real"], corr=S[e]["corr"], Q=S[e]["Q"], seen=q[0]))
    part = {str(n): [[afmq.score(F[i][o:o + n], B[i][o:o + n], 1000)[k] for k in ("Q", "blur_nm")] + [S[i]["Q"], S[i]["blur_nm"], i] for i in range(len(M)) for o in (0, 200)] for n in (10, 20, 40, 80, 160)}
    return dict(scans=S, pairs=P, dropped=dropped, partial=part)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    with mp.get_context("spawn").Pool(NP) as p: rnd = p.map(one, range(300), 5); gm = p.map(game, range(8), 1); tn = p.map(tune, range(12), 1)
    res = dict(seed0=SEED0, random=rnd, gaming=gm, tuning=tn, real=real_tests()); json.dump(res, open("results/validation.json", "w"), default=float)
