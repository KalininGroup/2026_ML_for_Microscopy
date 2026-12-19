"""1.15 P13: contact point by change-point model fitting vs the t115 threshold baseline.

Real-data metric (same as t115_contact.py): Forward vs Backward contact index at the same raster
position, share within 2 samples, against a shuffled-position control. We also report the excess
(paired minus shuffled), because a constant detector would score 100% paired agreement.
Synthetic metric (labelled ground truth, model-based): MAE in samples on simulated curves.

Detectors
  thr      t115 baseline (first 3 samples above baseline mean + 4 SD)
  cp-lin   two-regime fit: constant baseline, then linear ramp from c (least squares over c)
  cp-hz    same with Hertz ramp (i-c)^1.5
  cp-osc   cp-hz plus a sinusoid at the drive-crosstalk frequency estimated from the baseline
           quarter of the Backward segment (no Forward data used to set it)
Usage: .venv/bin/python p13_t115_changepoint.py
"""
import time, numpy as np
from nsdata import load


def thr_detect(f):   # verbatim copy of t115_contact.detect (that module runs on import)
    n = f.shape[1] // 4
    base = f[:, :n]
    above = f > (base.mean(1) + 4*base.std(1))[:, None]
    run = above[:, :-2] & above[:, 1:-1] & above[:, 2:]
    idx = np.arange(run.shape[1])
    run &= (idx >= n) & (idx+2 <= f.argmax(1)[:, None])
    return np.where(run.any(1), run.argmax(1), np.nan)

t0 = time.time()
rng = np.random.default_rng(42)


def omega_from(F):
    n = F.shape[1] // 4
    b = F[:, :n] - F[:, :n].mean(1, keepdims=True)
    P = (np.abs(np.fft.rfft(b * np.hanning(n), n=512, axis=1)) ** 2).mean(0)
    k = np.argmax(P[5:]) + 5
    return 2 * np.pi * k / 512


def cp_detect(F, mode, omega=None, lo=None):
    N, n = F.shape
    lo = n // 4 if lo is None else lo
    ipk = F.argmax(1)
    i = np.arange(n)
    W = ((i >= 0) & (i[None, :] <= ipk[:, None])).astype(float)   # whole approach up to the force peak
    best = np.full(N, np.inf); bestc = np.full(N, np.nan); second = np.full(N, np.inf)
    for c in range(lo, n - 3):
        ramp = np.clip(i - c, 0, None).astype(float)
        if mode != "lin":
            ramp = ramp ** 1.5
        cols = [np.ones(n), ramp]
        if mode == "osc":
            cols += [np.sin(omega * i), np.cos(omega * i)]
        X = np.stack(cols, 1)
        A = np.einsum("nl,li,lj->nij", W, X, X) + 1e-9 * np.eye(X.shape[1])
        b = np.einsum("nl,li,nl->ni", W, X, F)
        beta = np.linalg.solve(A, b[..., None])[..., 0]
        sse = (W * (F - beta @ X.T) ** 2).sum(1)
        valid = (c + 2 <= ipk) & (beta[:, 1] > 0)
        sse = np.where(valid, sse, np.inf)
        upd = sse < best
        second = np.where(upd, best, np.minimum(second, sse))
        bestc = np.where(upd, c, bestc); best = np.minimum(best, sse)
    return bestc, (second - best) / np.maximum(best, 1e-12)


def agree(a, b):
    out = []
    for other in (b, rng.permutation(b.ravel()).reshape(b.shape)):
        e = np.abs(a - other); e = e[np.isfinite(e)]
        out.append((np.mean(e <= 2), np.median(e), len(e)))
    return out


Df, Db = load("Forward"), load("Backward")
om = omega_from(Db["force_nN"])
print(f"crosstalk period from Backward baseline: {2*np.pi/om:.2f} samples")
dets = {
    "thr": lambda F: thr_detect(F),
    "cp-lin": lambda F: cp_detect(F, "lin")[0],
    "cp-hz": lambda F: cp_detect(F, "hz")[0],
    "cp-osc": lambda F: cp_detect(F, "osc", om)[0],
}
print("REAL  detector  detected_F detected_B  paired_within2  shuffled_within2  excess  paired_median")
real = {}
for name, f in dets.items():
    a = f(Df["force_nN"]); b = f(Db["force_nN"])
    (pw, pm, nn), (sw, sm, _) = agree(a, b)
    real[name] = (pw, sw)
    print(f"      {name:8s} {np.isfinite(a).sum():6d} {np.isfinite(b).sum():6d}   {100*pw:7.2f}%   {100*sw:7.2f}%   {100*(pw-sw):6.2f}pp  {pm:.1f}  (n={nn})")

# Synthetic curves with known contact: crosstalk sinusoid (real period, real amplitude spread) + white noise
# + Hertz-like ramp from c_true up to a peak, then a linear retract. Model-based: favours cp-osc by design.
Fr = Db["force_nN"]; n = Fr.shape[1]; q = n // 4; i = np.arange(n)
bl = Fr[:, :q] - Fr[:, :q].mean(1, keepdims=True)
S = np.stack([np.sin(om * i[:q]), np.cos(om * i[:q])], 1)
amp = np.linalg.norm(np.linalg.lstsq(S, bl.T, rcond=None)[0], axis=0)
resid = np.median((bl - (np.linalg.lstsq(S, bl.T, rcond=None)[0].T @ S.T)).std(1))
M = 4000
c_true = rng.integers(45, 70, M); pk = c_true + rng.integers(10, 25, M); pw_ = rng.choice([1.0, 1.5], M)
A_ = rng.choice(amp, M); ph = rng.uniform(0, 2 * np.pi, M)
fmax = rng.uniform(5, 15, M)
ramp = np.clip(i[None] - c_true[:, None], 0, None) ** pw_[:, None]
ramp = ramp / np.take_along_axis(ramp, pk[:, None], 1) * fmax[:, None]
ramp = np.where(i[None] <= pk[:, None], ramp, fmax[:, None] - 0.8 * (i[None] - pk[:, None]))
Fs = ramp + A_[:, None] * np.sin(om * i[None] + ph[:, None]) + rng.normal(0, resid, (M, n))
print(f"SYNTH n={M} crosstalk amp median {np.median(amp):.2f} nN, white sd {resid:.2f} nN, true c in [45,70)")
print("SYNTH detector  detected  MAE_samples  within2")
for name, f in dets.items():
    c = f(Fs); ok = np.isfinite(c); e = np.abs(c[ok] - c_true[ok])
    print(f"      {name:8s} {ok.mean()*100:6.1f}%  {e.mean():7.2f}   {100*np.mean(e <= 2):6.2f}%")
print(f"wall {time.time()-t0:.1f}s")
