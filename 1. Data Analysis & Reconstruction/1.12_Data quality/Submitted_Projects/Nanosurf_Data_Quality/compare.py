"""Standard image-quality metrics against Q, on the same simulated and real scans as validate.py. Writes results/compare.json."""
import json, os, sys, multiprocessing as mp, numpy as np
import afmq, metrics, twin
if len(sys.argv) < 2: sys.argv.append("6000000")
import validate as va
NP = int(os.environ.get("NP", 7))

def everything(f, b, z=None, model=None, size=1000):
    out = dict(metrics.panel(f, b, size, model)); r = afmq.score(f, b, size); out["Q (ours)"] = r["Q"]; out.update({"_" + k: r[k] for k in ("real", "clean", "guard", "blur_nm")})
    if z is not None:
        a, t = afmq.flatten(f), afmq.flatten(z[::2, ::2]); t, a = metrics.align(t, a)                 # true PSNR and SSIM: the known surface is the reference
        out.update({"true PSNR": metrics.psnr(a, t), "true SSIM": metrics.ssim(a, t), **{"true " + k: v for k, v in twin.truth(f, z).items()}})
    return out

def good(i):
    """Statistics of a good scan, to fit the NIQE-style model. Separate seeds from all tests."""
    r = np.random.default_rng(40_000_000 + i); z = twin.surface(40_000_000 + i, rq=r.uniform(.2, .4), corr=r.uniform(5, 10)); f, _ = twin.scan(z, R=r.uniform(4, 12), blur=r.uniform(5, 12), noise=r.uniform(.01, .04), pink=.03, hyst=0, seed=i); return metrics.nss(afmq.flatten(f))

def rnd(a): f, b, z, info = va.make(a[0]); return dict(everything(f, b, z, a[1]), art=info["art"], loop=info["loop"], kinds=info["kinds"])

def trick(a):
    i, M = a; s = va.SEED0 + 2000 + i; z = twin.surface(s); k = dict(noise=.06, pink=.05, seed=s, hyst=0); f, b = twin.scan(z, blur=11, **k); T = va.tricks(f, b); o = {"honest": everything(f, b, z, M)}
    for n, v in T.items():
        o[n] = everything(*(v[1] if n == "mix the two passes" else v[-1]), z, M)                      # 50% mixing makes the passes identical, so use 30%
    o["more noise"] = everything(*twin.scan(z, blur=11, **dict(k, noise=.3)), z, M); o["slow feedback"] = everything(*twin.scan(z, blur=80, **k), z, M); o["ringing feedback"] = everything(*twin.scan(z, gain=2.35, **k), z, M)
    o["blunt tip"] = everything(*twin.scan(z, blur=11, R=60, **k), z, M); o["double tip"] = everything(*twin.scan(z, blur=11, double=(20, 0, .1), **k), z, M); return o

def tune(a):
    i, M = a; s = va.SEED0 + 3000 + i; z = twin.surface(s); return [everything(*twin.scan(z, gain=g, noise=(.03, .06, .12, .2)[i % 4], seed=s), z, M) for g in np.arange(.3, 2.45, .15)]

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(NP) as p:
        F = np.vstack(p.map(good, range(60))); M = (F.mean(0), np.cov(F.T))
        R = dict(random=p.map(rnd, [(i, M) for i in range(300)], 5), train=p.map(rnd, [(i, M) for i in range(1000, 1300)], 5), tricks=p.map(trick, [(i, M) for i in range(8)], 1), tuning=p.map(tune, [(i, M) for i in range(12)], 1))
    d = np.load("data/silicon.npz"); R["names"] = [m["name"] for m in json.loads(str(d["meta"]))]; R["real"] = [everything(f, b, None, M) for f, b in zip(d["topo_for"], d["topo_bac"])]; R["niqe_model"] = [M[0].tolist(), M[1].tolist()]
    R["pairs"] = json.load(open("results/validation.json"))["real"]["pairs"]; json.dump(R, open("results/compare.json", "w"), default=float)
