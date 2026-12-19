"""1.25 reconstruction-free detector: fit the periodic lattice to the MEASURED pixels only, then look for
dark sites in the residual of the measured pixels (normalized convolution), no image reconstruction.
- Same sampling masks as the baseline (rng = default_rng(i), m = rng.random < frac), same dev/eval split,
  same matcher (imported from defect125.py), k tuned on dev 1-10, reported on eval 11-50.
- Lattice: support = top 0.1% bins of the FFT of the zero-filled sparse image (= type-1 NUFFT of the samples
  on the grid), coefficients solved by least squares on the measured pixels with CG (normal equations via FFT).
usage: defect125_lattice.py data125/atomic_defects/WSe2 [--sigma 2.5] [--keep 99.9] [--iters 25]
"""
import sys, time, argparse, numpy as np
from multiprocessing import Pool
from pathlib import Path
from scipy.ndimage import gaussian_filter, minimum_filter
ap = argparse.ArgumentParser(); ap.add_argument("D"); ap.add_argument("--sigma", type=float, default=2.5)
ap.add_argument("--keep", type=float, default=99.9); ap.add_argument("--iters", type=int, default=25)
A = ap.parse_args()
sys.argv = [sys.argv[0], A.D]; sys.path.insert(0, str(Path(__file__).parent))
import defect125 as B                                   # baseline loader, matcher, split, k grid (unchanged)

def lattice_fit(a, m, keep, iters):
    mu = a[m].mean(); y = np.where(m, a - mu, 0.0)
    Fz = np.fft.fft2(y); S = np.abs(Fz) >= np.percentile(np.abs(Fz), keep)   # Bragg support from samples
    S[0, 0] = True
    Aop = lambda c: np.fft.fft2(m * np.fft.ifft2(np.where(S, c, 0))) * S       # S^T F M F^-1 S
    b = Fz * S / m.size; c = np.zeros_like(b); r = b - Aop(c) / m.size; p = r.copy(); rs = np.vdot(r, r).real
    for _ in range(iters):                                                     # conjugate gradient
        Ap = Aop(p) / m.size; al = rs / np.vdot(p, Ap).real; c += al * p; r -= al * Ap
        rn = np.vdot(r, r).real
        if rn < 1e-12 * np.vdot(b, b).real: break
        p = r + rn / rs * p; rs = rn
    return mu + np.real(np.fft.ifft2(c))

def zmap_sparse(a, m, sigma, keep, iters):
    lat = lattice_fit(a, m, keep, iters)
    res = np.where(m, a - lat, 0.0)
    num = gaussian_filter(res, sigma); den = gaussian_filter(m.astype(float), sigma)
    r = num / np.maximum(den, 1e-6)
    # local noise level of the averaged residual ~ 1/sqrt(effective sample count)
    neff = den ** 2 / np.maximum(gaussian_filter(m.astype(float), sigma / np.sqrt(2)) / (4 * np.pi * sigma ** 2), 1e-9)
    r = r * np.sqrt(np.maximum(neff, 1e-6)); med = np.median(r)
    return (r - med) / (1.4826 * np.median(np.abs(r - med)) + 1e-9)

def work(job):
    i, frac = job; a, G = B.load(i); t0 = time.perf_counter()
    if frac >= 1: m = np.ones(a.shape, bool)
    else: rng = np.random.default_rng(i); m = rng.random(a.shape) < frac   # identical to baseline recon()
    z = zmap_sparse(a, m, A.sigma, A.keep, A.iters); t1 = time.perf_counter()
    out = {round(float(k), 2): B.score(B.detect(z, k), G) for k in B.KS}
    return i, frac, out, t1 - t0

if __name__ == "__main__":
    T0 = time.time(); jobs = [(i, f) for f in (1.0, 0.25, 0.10, 0.05) for i in B.DEV + B.EVAL]
    with Pool(6) as p: res = p.map(work, jobs)
    print(f"lattice-fit residual detector sigma={A.sigma} keep={A.keep} iters={A.iters}; eval {B.EVAL[0]}-{B.EVAL[-1]}, tol {B.TOL}px")
    for f in (1.0, 0.25, 0.10, 0.05):
        def agg(ids, k):
            tp = fp = fn = 0; d = []
            for i, ff, out, _ in res:
                if ff == f and i in ids: a_, b_, c_, dd = out[k]; tp += a_; fp += b_; fn += c_; d += dd
            pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
            return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9), tp, fp, fn, d
        best = max((round(float(k), 2) for k in B.KS), key=lambda k: agg(B.DEV, k)[2])
        pr, rc, f1, tp, fp, fn, d = agg(B.EVAL, best); tt = np.mean([r[3] for r in res if r[1] == f])
        print(f"sampling {f:4.0%}: k={best:.2f} (dev F1 {agg(B.DEV, best)[2]:.3f}) | EVAL precision {pr:.3f} recall {rc:.3f} F1 {f1:.3f} "
              f"TP {tp} FP {fp} FN {fn} | loc err mean {np.mean(d) if d else float('nan'):.2f} px | fit+map {tt:.2f} s/img")
    print(f"total wall {time.time()-T0:.1f}s")
