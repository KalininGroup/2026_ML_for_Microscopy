"""Fit camLCal, ellip, ellipAng from the Au diffraction spot positions, by matching to simulated patterns
(same specimen => same spots; distortion moves them)."""
import numpy as np, sys
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter, median_filter, gaussian_filter
sys.path.insert(0, "c1_twin")
import synth

def bgsub(P):
    P = gaussian_filter(P.astype(float), 0.8); return P - median_filter(P, size=25)

def template(r0, n=16, rmin=30):
    Q = bgsub(r0); yy, xx = np.indices(Q.shape); rr = np.hypot(yy - 127.5, xx - 127.5); Q[rr < rmin] = 0
    mm = (Q == maximum_filter(Q, 9)) & (Q > 0); i = np.argwhere(mm); return i[np.argsort(-Q[mm])][:n]

def feats(P, tpl, hw=4):
    G = gaussian_filter(P.astype(float), 0.8); out = []
    for t in tpl:
        y0, x0 = t  # local background = median of a 31x31 window; search the local max near template within +-6 px
        W = G[y0 - 15:y0 + 16, x0 - 15:x0 + 16]; Wb = W - np.median(W)
        sub = Wb[9:22, 9:22]; j = np.unravel_index(np.argmax(sub), sub.shape)
        y1, x1 = y0 - 6 + j[0], x0 - 6 + j[1]; Q = G - np.median(W)
        s = np.clip(Q[y1 - hw:y1 + hw + 1, x1 - hw:x1 + hw + 1], 0, None); yy, xx = np.mgrid[-hw:hw + 1, -hw:hw + 1]
        out.append([y1 + (s * yy).sum() / s.sum(), x1 + (s * xx).sum() / s.sum()])
    return np.array(out)

def fit_diff(pat, base):
    r0 = synth.render(base, parts=("diff",))["diff"]; tpl0 = template(r0, n=24)
    # coarse stage: radial scale s maximising summed background-subtracted data intensity at scaled template spots (robust to 9 px shifts)
    Q = bgsub(pat); c = np.array([127.5, 127.5]); ss = np.arange(0.88, 1.1201, 0.0005)
    def hit(s):
        p = c + s * (tpl0 - c); y = np.clip(np.round(p[:, 0]).astype(int), 2, 253); x = np.clip(np.round(p[:, 1]).astype(int), 2, 253)
        return sum(Q[y + dy, x + dx].max() if False else Q[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)).sum()
    s0 = ss[int(np.argmax([hit(s) for s in ss]))]
    b0 = dict(base); b0["camLCal"] = float(s0)
    r1 = synth.render(b0, parts=("diff",))["diff"]; tpl = template(r1); fd = feats(pat, tpl)
    base = b0
    def sim(x):
        p = dict(base); p.update(camLCal=float(np.clip(x[0], .88, 1.12)), ellip=float(np.clip(x[1], 0, .06)), ellipAng=float(((x[2] + 90) % 180) - 90))
        return feats(synth.render(p, parts=("diff",))["diff"], tpl)
    cost = lambda x: ((sim(x) - fd) ** 2).sum()
    best = None
    for ang in (-60, 0, 60):
        s = [s0, 0.02, ang]
        res = minimize(cost, s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=250, initial_simplex=np.array(
            [s, [s[0] + .03, s[1], s[2]], [s[0], s[1] + .01, s[2]], [s[0], s[1], s[2] + 30]])))
        if best is None or res.fun < best.fun: best = res
    x = best.x
    return {"camLCal": x[0], "ellip": x[1], "ellipAng": ((x[2] + 90) % 180) - 90}, best.fun

if __name__ == "__main__":
    base = synth.base_profile()
    for seed in [int(s) for s in (sys.argv[1:] or range(1, 6))]:
        truth = synth.random_profile(seed)
        data = synth.render(truth, noise_seed=100 + seed, parts=("diff",))["diff"]
        est, f = fit_diff(data, base)
        print(seed, "truth", {k: round(truth[k], 4) for k in est}, "est", {k: round(float(v), 4) for k, v in est.items()}, "cost", round(f, 3), flush=True)
