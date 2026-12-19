"""1.25 baseline: random pixel sampling -> linear interpolation -> Bragg-residual dark-spot detector.
Detector: remove the periodic lattice (keep top 0.1% FFT amplitudes), smooth the residual (sigma 2.5 px),
robust z-score, local minima below -k are defects. k is tuned on dev images, reported on eval images."""
import sys, time, numpy as np
from multiprocessing import Pool
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.interpolate import griddata
from scipy.optimize import linear_sum_assignment

D = sys.argv[1]; TOL = 4.0; N = 1024
DEV = list(range(1, 11)); EVAL = list(range(11, 51)); KS = np.arange(2.0, 6.01, 0.25)

def load(i):
    a = np.asarray(Image.open(f'{D}/image/{i}.png')).astype(np.float64)
    bb = np.loadtxt(f'{D}/bbox/{i}.txt').reshape(-1, 5)
    return a, np.c_[bb[:, 1] * N - 0.5, bb[:, 2] * N - 0.5]

def recon(a, frac, seed):
    rng = np.random.default_rng(seed)
    m = rng.random(a.shape) < frac
    ys, xs = np.nonzero(m)
    gy, gx = np.mgrid[0:N, 0:N]
    r = griddata((ys, xs), a[m], (gy, gx), method='linear')
    bad = np.isnan(r)
    if bad.any():
        r[bad] = griddata((ys, xs), a[m], (gy[bad], gx[bad]), method='nearest')
    return r

def zmap(a):
    F = np.fft.fft2(a - a.mean()); A = np.abs(F)
    lat = np.real(np.fft.ifft2(F * (A > np.percentile(A, 99.9))))
    r = gaussian_filter(a - a.mean() - lat, 2.5)
    med = np.median(r)
    return (r - med) / (1.4826 * np.median(np.abs(r - med)) + 1e-9)

def detect(z, k):
    pk = (z == minimum_filter(z, size=9)) & (z < -k)
    ys, xs = np.nonzero(pk)
    return np.c_[xs, ys].astype(float)

def score(P, G):
    if len(P) == 0 or len(G) == 0: return 0, len(P), len(G), []
    Dm = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
    r, c = linear_sum_assignment(np.where(Dm <= TOL, Dm, 1e6))
    d = [Dm[i, j] for i, j in zip(r, c) if Dm[i, j] <= TOL]
    return len(d), len(P) - len(d), len(G) - len(d), d

def work(job):
    i, frac = job
    a, G = load(i)
    t0 = time.perf_counter()
    x = a if frac >= 1 else recon(a, frac, seed=i)
    t1 = time.perf_counter()
    z = zmap(x)
    out = {}
    for k in KS:
        out[round(float(k), 2)] = score(detect(z, k), G)
    t2 = time.perf_counter()
    return i, frac, out, t1 - t0, (t2 - t1) / len(KS)

if __name__ == '__main__':
    T0 = time.time()
    jobs = [(i, f) for f in (1.0, 0.25, 0.10) for i in DEV + EVAL]
    with Pool(8) as p: res = p.map(work, jobs)
    print(f'images: dev {DEV[0]}-{DEV[-1]} (threshold tuning), eval {EVAL[0]}-{EVAL[-1]} ({len(EVAL)} images, 1024x1024); match tolerance {TOL} px, one-to-one (Hungarian)')
    for f in (1.0, 0.25, 0.10):
        def agg(ids, k):
            tp = fp = fn = 0; d = []
            for i, ff, out, *_ in res:
                if ff == f and i in ids:
                    a, b, c, dd = out[k]; tp += a; fp += b; fn += c; d += dd
            pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
            return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9), tp, fp, fn, d
        best = max((round(float(k), 2) for k in KS), key=lambda k: agg(DEV, k)[2])
        pr, rc, f1, tp, fp, fn, d = agg(EVAL, best)
        tr = np.mean([r[3] for r in res if r[1] == f]); td = np.mean([r[4] for r in res if r[1] == f])
        print(f'sampling {f:4.0%}: k={best:.2f} (dev F1 {agg(DEV, best)[2]:.3f}) | EVAL precision {pr:.3f} recall {rc:.3f} F1 {f1:.3f} '
              f'TP {tp} FP {fp} FN {fn} | loc err mean {np.mean(d):.2f} px | recon {tr:.2f} s/img, detect {td*1000:.0f} ms/img')
    print(f'total wall {time.time()-T0:.1f}s')
