"""Fit magCal, scanAspect, scanShear, sourceSize from the HAADF-STEM image by matching FFT peak positions/amplitudes
to simulated images (simulation matching; the sim is ~60 ms)."""
import numpy as np, sys
from scipy.optimize import minimize
sys.path.insert(0, "c1_twin")
import synth

PAD = 4
def spectrum(img):
    a = img - img.mean(); n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fftshift(np.fft.fft2(a * w, s=(n * PAD, n * PAD)))
    return np.abs(F) ** 2

def centroid(P, c, hw=3):
    y0, x0 = int(round(c[0])), int(round(c[1]))
    sub = P[y0 - hw:y0 + hw + 1, x0 - hw:x0 + hw + 1]
    # refine around local max inside window
    j = np.unravel_index(np.argmax(sub), sub.shape); y1, x1 = y0 - hw + j[0], x0 - hw + j[1]
    sub = P[y1 - hw:y1 + hw + 1, x1 - hw:x1 + hw + 1]
    yy, xx = np.mgrid[-hw:hw + 1, -hw:hw + 1]
    return np.array([y1 + (sub * yy).sum() / sub.sum(), x1 + (sub * xx).sum() / sub.sum()]), sub.sum()

def template(img0, npk=14, rmin=8):
    P = spectrum(img0); n = P.shape[0]; c = n // 2
    from scipy.ndimage import maximum_filter
    m = (P == maximum_filter(P, size=15)) & (np.hypot(*(np.indices(P.shape) - c)) > rmin * PAD)
    idx = np.argwhere(m); idx = idx[np.argsort(-P[m])][:npk * 2]
    # keep one of each +-pair
    keep = []
    for p in idx:
        if not any(np.allclose(p, 2 * c - q, atol=2) for q in keep):
            keep.append(p)
    return np.array(keep[:npk]), c

def features(img, tpl):
    P = spectrum(img); pos = []; amp = []
    for t in tpl:
        p, a = centroid(P, t); pos.append(p); amp.append(a)
    amp = np.array(amp)
    return np.array(pos), np.log(amp / amp[0])

def fit_stem(img, base, n_amp_w=1.0, x0=None):
    t = synth.tem()
    r0 = synth.render(base, parts=("stem",))["stem"]
    tpl, c = template(r0)
    pd, ad = features(img, tpl)
    def sim_feat(x):
        p = dict(base); p.update(magCal=float(np.clip(x[0], .9, 1.1)), scanAspect=float(np.clip(x[1], .94, 1.06)),
                                 scanShear=float(np.clip(x[2], -4, 4)), sourceSize=float(np.clip(x[3], 0.3, 1.6)))
        return features(synth.render(p, parts=("stem",))["stem"], tpl)
    def cost(x):
        ps, as_ = sim_feat(x)
        return ((ps - pd) ** 2).sum() + n_amp_w * 0.05 * ((as_ - ad) ** 2).sum()
    starts = [[1.0, 1.0, 0.0, s] for s in (0.5, 0.9, 1.3)] if x0 is None else [x0]
    best = None
    for s in starts:
        res = minimize(cost, s, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=400, initial_simplex=np.array(
            [s, [s[0] + 0.02, s[1], s[2], s[3]], [s[0], s[1] + 0.02, s[2], s[3]], [s[0], s[1], s[2] + 1.0, s[3]], [s[0], s[1], s[2], s[3] + 0.3]])))
        if best is None or res.fun < best.fun: best = res
    return dict(zip(["magCal", "scanAspect", "scanShear", "sourceSize"], best.x)), best.fun

if __name__ == "__main__":
    base = synth.base_profile()
    tot = []
    for seed in [int(s) for s in (sys.argv[1:] or range(1, 6))]:
        truth = synth.random_profile(seed)
        data = synth.render(truth, noise_seed=100 + seed, parts=("stem",))["stem"]
        est, f = fit_stem(data, base)
        err = {k: round(est[k] - truth[k], 4) for k in est}
        print(seed, "truth", {k: round(truth[k], 3) for k in est}, "err", err, "cost", round(f, 3), flush=True)
