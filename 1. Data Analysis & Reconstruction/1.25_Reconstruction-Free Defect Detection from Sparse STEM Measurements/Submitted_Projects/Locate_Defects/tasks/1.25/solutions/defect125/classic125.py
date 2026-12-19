"""1.25 classical methods on the baseline's exact masks / detector / split.
  griddata : baseline (linear griddata fill, then FFT-lattice residual detector)
  nconv    : fast fill by normalised convolution (Gaussian, sigma picked on dev), same detector
  lattice  : reconstruction-free. Lattice frequencies from the observed pixels, harmonic amplitudes
             least-squares fitted per 128 px tile on observed pixels only, residual taken at observed
             pixels only and smoothed by normalised convolution (sigma 2.5). No image is rebuilt.
usage (repo root): .venv-shared/bin/python recon-a/defect125/classic125.py lattice [fracs]
"""
import sys, time, json
import numpy as np
from multiprocessing import Pool
from scipy.interpolate import griddata
from scipy.ndimage import maximum_filter
from common125 import (load, mask, zmap, zmap_from_residual, detect, score, nconv, pick_and_report,
                       KS, DEV, EVAL, N)

METHOD = sys.argv[1]
FRACS = [float(f) for f in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.05, 0.10, 0.25, 0.50]
SIGMAS = [0.75, 1.0, 1.5, 2.0]          # nconv only, picked on dev


def fill_griddata(a, m):
    ys, xs = np.nonzero(m)
    gy, gx = np.mgrid[0:N, 0:N]
    r = griddata((ys, xs), a[m], (gy, gx), method='linear')
    bad = np.isnan(r)
    if bad.any():
        r[bad] = griddata((ys, xs), a[m], (gy[bad], gx[bad]), method='nearest')
    return r


def lattice_freqs(a, m, K=40):
    f0, _ = nconv(a, m, 1.5)
    F = np.abs(np.fft.fft2(f0 - f0.mean()))
    ky = np.fft.fftfreq(N)[:, None] * np.ones((1, N)); kx = np.ones((N, 1)) * np.fft.fftfreq(N)[None, :]
    rad = np.hypot(ky, kx) * N
    F[rad < 8] = 0                                       # no DC / slow background
    half = (ky > 0) | ((ky == 0) & (kx > 0))
    F = np.where(half, F, 0)
    pk = (F == maximum_filter(F, size=5, mode='wrap')) & (F > 0)
    idx = np.argsort(F[pk])[::-1][:K]
    return np.c_[ky[pk][idx], kx[pk][idx]]


def lattice_z(a, m, tile=128, step=64, sig=2.5):
    fr = lattice_freqs(a, m)
    T = np.zeros((N, N)); Wt = np.zeros((N, N))
    w1 = np.hanning(tile + 2)[1:-1]; w2 = np.outer(w1, w1)
    yy, xx = np.mgrid[0:tile, 0:tile]
    for y0 in range(0, N - tile + 1, step):
        for x0 in range(0, N - tile + 1, step):
            ph = 2 * np.pi * ((yy + y0)[..., None] * fr[:, 0] + (xx + x0)[..., None] * fr[:, 1])
            X = np.concatenate([np.ones((tile, tile, 1)), np.cos(ph), np.sin(ph)], -1)
            mm = m[y0:y0 + tile, x0:x0 + tile]
            coef = np.linalg.lstsq(X[mm], a[y0:y0 + tile, x0:x0 + tile][mm], rcond=None)[0]
            T[y0:y0 + tile, x0:x0 + tile] += (X @ coef) * w2; Wt[y0:y0 + tile, x0:x0 + tile] += w2
    T /= np.maximum(Wt, 1e-9)
    res = np.where(m, a - T, 0.0)
    r, den = nconv(res, m, sig)
    return zmap_from_residual(r)


def work(job):
    i, frac = job
    a, G = load(i)
    m = mask(a, frac, seed=i)
    t0 = time.perf_counter()
    zs = {}
    if METHOD == 'griddata':
        zs[None] = zmap(fill_griddata(a, m))
    elif METHOD == 'nconv':
        for s in SIGMAS:
            zs[s] = zmap(nconv(a, m, s)[0])
    elif METHOD == 'lattice':
        zs[None] = lattice_z(a, m)
    t1 = time.perf_counter()
    out = {s: {round(float(k), 2): score(detect(z, k), G) for k in KS} for s, z in zs.items()}
    return i, frac, out, (t1 - t0) / len(zs)


if __name__ == '__main__':
    T0 = time.time()
    jobs = [(i, f) for f in FRACS for i in DEV + EVAL]
    with Pool(6) as p:
        res = p.map(work, jobs)
    rows = []
    for f in FRACS:
        rf = [r for r in res if r[1] == f]
        variants = list(rf[0][2].keys())
        # pick the variant (nconv sigma) and k on DEV only
        best = None
        for v in variants:
            per = {r[0]: r[2][v] for r in rf}
            k, f1dev, ev = pick_and_report(per, [round(float(k), 2) for k in KS])
            if best is None or f1dev > best[1]:
                best = (k, f1dev, ev, v)
        k, f1dev, ev, v = best
        t = float(np.mean([r[3] for r in rf]))
        row = dict(method=METHOD, frac=f, variant=v, k=k, dev_F1=f1dev, ms_per_img=1000 * t, **ev)
        rows.append(row)
        print(f"{METHOD:8s} {f:5.0%} var={v} k={k:.2f} devF1 {f1dev:.3f} | EVAL P {ev['precision']:.3f} R {ev['recall']:.3f} "
              f"F1 {ev['F1']:.3f} TP {ev['TP']} FP {ev['FP']} FN {ev['FN']} loc {ev['loc_err']:.2f}px | {1000*t:.0f} ms/img", flush=True)
    json.dump(rows, open(f'recon-a/defect125/out_{METHOD}.json', 'w'), indent=1)
    print(f'wall {time.time() - T0:.1f}s')
