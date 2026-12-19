"""P12 task 2.2: same scorer as task22_graphene_ff.py (val R^2 of the Morse-type PMF prediction vs
-ln g(r) on frames 40-49, bins with >=5 counts in the fit window), but a better-posed fit on train:

  m1 'poisson-morse'  : Morse PMF fitted by Poisson maximum likelihood on the raw train pair COUNTS
                        (expected count = exp(-U(r)) * norm * shell area), instead of least squares on
                        -ln of a thresholded histogram. Uses every bin, weights by information.
  m2 'poisson-gauss'  : 3-parameter harmonic well (U = k/2 (r-re)^2 + u0), a Gaussian bond-length
                        distribution blurred by localisation noise. Fewer parameters, less variance.
  ceiling             : noise ceiling, R^2 of the val histogram's own smooth (Gaussian-kernel) fit
                        evaluated on Poisson resamples of it; no train model can beat it on average.
Also an independent check: fitted Si-C r_e against DFT for substitutional Si in graphene.
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, 'scripts')
from task22_graphene_ff import compute_gr, morse  # same histogramming as the baseline

t0 = time.time()
d = np.load('data22/3DStack13-1-coord.npy', allow_pickle=True).item()
from scipy.spatial import cKDTree
nn = np.concatenate([cKDTree(d[f][d[f][:, 2] == 0, :2]).query(d[f][d[f][:, 2] == 0, :2], k=2)[0][:, 1]
                     for f in range(40)])
px = 1.42 / np.median(nn)
edges = np.linspace(0.5, 4.5, 161); mid = 0.5 * (edges[1:] + edges[:-1])
shell = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
rng = np.random.default_rng(0)


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def nll(theta, U, r, h, scale):
    # h ~ Poisson(lambda), lambda = scale * exp(-U(r))  (scale = norm * shell area, from g(r) def.)
    lam = scale * np.exp(-U(r, *theta))
    return np.sum(lam - h * np.log(lam + 1e-300))


harm = lambda r, k, re, u0: 0.5 * k * (r - re) ** 2 + u0
for pair, lo, hi, p0 in [('C-C', 1.10, 1.85, [3.0, 2.5, 1.42, -3.0]), ('Si-C', 1.25, 2.15, [2.0, 2.0, 1.70, -2.0])]:
    gtr, htr = compute_gr(d, range(40), pair, edges, px)
    gva, hva = compute_gr(d, range(40, 50), pair, edges, px)
    scale_tr = np.where(gtr > 0, htr / np.maximum(gtr, 1e-300), np.nan)
    scale_tr = np.nanmedian(scale_tr / shell) * shell  # norm_factor * shell area
    w = (mid >= lo) & (mid <= hi)
    vva = w & (hva >= 5) & (gva > 0)
    uva, rva = -np.log(gva[vva]), mid[vva]
    out = {}
    # baseline replica (least squares on -ln g, bins >=15)
    from scipy.optimize import curve_fit
    vtr = w & (htr >= 15) & (gtr > 0)
    pb, _ = curve_fit(morse, mid[vtr], -np.log(gtr[vtr]), p0=p0, maxfev=10000)
    out['baseline LSQ-Morse'] = (r2(uva, morse(rva, *pb)), pb[2])
    # m1 Poisson Morse
    res = minimize(nll, pb, args=(morse, mid[w], htr[w], scale_tr[w]), method='Nelder-Mead',
                   options=dict(maxiter=20000, xatol=1e-6, fatol=1e-6))
    out['m1 Poisson-Morse'] = (r2(uva, morse(rva, *res.x)), res.x[2])
    # m2 Poisson harmonic
    k0 = 2 * pb[0] * pb[1] ** 2
    res2 = minimize(nll, [k0, pb[2], pb[3]], args=(harm, mid[w], htr[w], scale_tr[w]), method='Nelder-Mead',
                    options=dict(maxiter=20000, xatol=1e-6, fatol=1e-6))
    out['m2 Poisson-harmonic'] = (r2(uva, harm(rva, *res2.x)), res2.x[1])
    # noise ceiling: smooth val histogram = "truth", score its Poisson resamples
    smooth = gaussian_filter1d(hva.astype(float), 2.0)
    norm_va = np.where(gva > 0, hva / np.maximum(gva, 1e-300), np.nan); nv = np.nanmedian(norm_va / shell) * shell
    cs = []
    for _ in range(500):
        hs = rng.poisson(smooth)
        v = w & (hs >= 5)
        cs.append(r2(-np.log(hs[v] / nv[v]), -np.log(smooth[v] / nv[v])))
    out['noise ceiling (oracle smooth val)'] = (float(np.mean(cs)), float('nan'))
    # sensitivity: val R^2 is dominated by counting noise -> report split-half val reliability
    ga, ha = compute_gr(d, range(40, 50, 2), pair, edges, px)
    gb, hb = compute_gr(d, range(41, 50, 2), pair, edges, px)
    vv = w & (ha >= 5) & (hb >= 5)
    out['split-half val R2 (even vs odd frames)'] = (r2(-np.log(ga[vv]), -np.log(gb[vv])), float('nan'))
    print(f'\n=== {pair}  (train pairs in window {int(htr[w].sum())}, val {int(hva[w].sum())})')
    for k, (s, re) in out.items():
        print(f'{k:42s} val R2 = {s:+.4f}   r_e = {re:.4f} A')
print('\nIndependent check: DFT Si-C bond for 3-fold substitutional Si in graphene ~1.77-1.79 A '
      '(Ramasse et al., Nano Lett. 13, 4989 (2013), doi:10.1021/nl304187e); C-C 1.42 A is the calibration.')
print(f'wall {time.time()-t0:.1f} s')


# ---- m3: recency window chosen by an INNER split (train 0-29 -> score 30-39), then refit on the
# chosen window ending at frame 39 and scored once on 40-49. Beam damage makes frames non-stationary
# (atom count 2042 -> 1457), so the most recent frames may predict better. m4: Si-C as a scaled copy
# of the C-C Morse shape, U_SiC(r) = U_CC(r/s) + c (2 params, borrows the well-determined C-C shape).
from scipy.optimize import curve_fit


def lsq_morse(frames, pair, lo, hi, p0):
    g, h = compute_gr(d, frames, pair, edges, px)
    v = (mid >= lo) & (mid <= hi) & (h >= 15) & (g > 0)
    return curve_fit(morse, mid[v], -np.log(g[v]), p0=p0, maxfev=20000)[0]


def score(frames, pair, lo, hi, U):
    g, h = compute_gr(d, frames, pair, edges, px)
    v = (mid >= lo) & (mid <= hi) & (h >= 5) & (g > 0)
    return r2(-np.log(g[v]), U(mid[v]))


print('\n=== m3 recency window (inner split picks window length L)')
for pair, lo, hi, p0 in [('C-C', 1.10, 1.85, [3.0, 2.5, 1.42, -3.0]), ('Si-C', 1.25, 2.15, [2.0, 2.0, 1.70, -2.0])]:
    inner = {}
    for L in (5, 10, 20, 30):
        try:
            p = lsq_morse(range(30 - L, 30), pair, lo, hi, p0)
            inner[L] = score(range(30, 40), pair, lo, hi, lambda r: morse(r, *p))
        except Exception:
            inner[L] = -np.inf
    Lb = max(inner, key=inner.get)
    p = lsq_morse(range(40 - Lb, 40), pair, lo, hi, p0)
    print(f'{pair}: inner R2 by L {dict((k, round(v, 3)) for k, v in inner.items())} -> L={Lb}; '
          f'test R2 (40-49) = {score(range(40, 50), pair, lo, hi, lambda r: morse(r, *p)):+.4f}')

pcc = lsq_morse(range(40), 'C-C', 1.10, 1.85, [3.0, 2.5, 1.42, -3.0])
g, h = compute_gr(d, range(40), 'Si-C', edges, px)
v = (mid >= 1.25) & (mid <= 2.15) & (h >= 15) & (g > 0)
f = lambda r, s, c: morse(r / s, *pcc) + c
ps, _ = curve_fit(f, mid[v], -np.log(g[v]), p0=[1.15, 0.0])
print(f'\n=== m4 Si-C = scaled C-C shape: s = {ps[0]:.4f} (r_e = {ps[0]*pcc[2]:.4f} A), '
      f'test R2 (40-49) = {score(range(40, 50), "Si-C", 1.25, 2.15, lambda r: f(r, *ps)):+.4f}')
print(f'wall {time.time()-t0:.1f} s')
