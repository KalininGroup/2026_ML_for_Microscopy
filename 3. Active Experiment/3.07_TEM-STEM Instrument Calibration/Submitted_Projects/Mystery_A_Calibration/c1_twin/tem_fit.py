"""Fit CsUnc, Cc, dE, convTEM from the Au/carbon focal series.  Same specimen as the simulator => compare images directly
(NCC of band-passed images, summed over the 5 defoci), starting from a radial-power-spectrum grid on CsUnc.
magCal (from the STEM fit) is passed in."""
import numpy as np, sys, time
from scipy.optimize import minimize
sys.path.insert(0, "c1_twin")
import synth

def bp(img, lo=0.02, hi=0.45):
    a = img - img.mean(); n = a.shape[0]
    F = np.fft.fft2(a); k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    F *= ((k > lo) & (k < hi)); return np.fft.ifft2(F).real

def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30)

def radial_ps(img, nbins=100):
    a = img - img.mean(); f = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))) ** 2
    y, x = np.indices(f.shape); r = np.hypot(y - f.shape[0] // 2, x - f.shape[1] // 2).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1); return np.log(p[3:nbins])

def fit_tem(series, base, magCal=1.0, verbose=True):
    b = dict(base); b["magCal"] = float(magCal)
    data_bp = [bp(s) for s in series]; data_ps = [radial_ps(s) for s in series]
    def sim(cs, cc, de, cv):
        p = dict(b); p.update(CsUnc=float(np.clip(cs, .7, 3.0)), Cc=float(np.clip(cc, .9, 3.1)), dE=float(np.clip(de, .25, 1.3)), convTEM=float(np.clip(cv, .02, .16)))
        return synth.render(p, parts=("tem",))["tem"]
    # stage 1: radial-PS grid over Cs (the phase-shift) at mid values of the rest
    best = None
    for cs in np.arange(0.8, 2.81, 0.1):
        s = sim(cs, 2.0, 0.75, 0.09)
        c = sum(np.mean(((radial_ps(x) - d) - (radial_ps(x) - d).mean()) ** 2) for x, d in zip(s, data_ps))
        if best is None or c < best[0]: best = (c, cs)
    if verbose: print("  stage1 Cs", best[1], flush=True)
    # stage 2: image NCC, scan Cs finely first (cheap, 1-D), then NM on all four
    def negncc(x):
        s = sim(*x); return -np.mean([ncc(bp(a), d) for a, d in zip(s, data_bp)])
    def sse(x):  # ML for Poisson~Gaussian noise var=mean=200 on sim normalised to mean 200 (keeps absolute contrast -> envelope)
        s = sim(*x); return sum((((a / a.mean() * 200.0) - d) ** 2).sum() for a, d in zip(s, series)) / 200.0 / series.size
    cs_scan = [(negncc([cs, 2.0, 0.75, 0.09]), cs) for cs in np.arange(best[1] - 0.15, best[1] + 0.151, 0.01)]
    cs0 = min(cs_scan)[1]
    if verbose: print("  stage2 Cs", round(cs0, 3), "ncc", -min(cs_scan)[0], flush=True)
    x0 = np.array([cs0, 2.0, 0.75, 0.09]); sc = np.array([0.02, 0.4, 0.15, 0.02])
    out = None
    for cc0, de0 in ((1.5, 0.5), (2.5, 0.9)):
        x0 = np.array([cs0, cc0, de0, 0.09])
        res = minimize(sse, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=200,
                       initial_simplex=np.vstack([x0] + [x0 + np.eye(4)[i] * sc[i] for i in range(4)])))
        if verbose: print("  NM start", cc0, de0, "->", np.round(res.x, 3), "sse", round(res.fun, 5), flush=True)
        if out is None or res.fun < out.fun: out = res
    x = out.x
    return dict(CsUnc=x[0], Cc=x[1], dE=x[2], convTEM=x[3]), out.fun

if __name__ == "__main__":
    base = synth.base_profile()
    for seed in [int(s) for s in (sys.argv[1:] or range(1, 4))]:
        truth = synth.random_profile(seed)
        data = synth.render(truth, noise_seed=100 + seed, parts=("tem",))["tem"]
        t0 = time.time()
        est, f = fit_tem(data, base, magCal=truth["magCal"])
        print(seed, "truth", {k: round(truth[k], 3) for k in est}, "est", {k: round(float(v), 3) for k, v in est.items()}, "ncc", round(f, 3), "t", round(time.time() - t0), flush=True)
