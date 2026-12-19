"""Step vs ramp on the T1 radius history (round fracture vs blunting), whole scan.
Usage: python notebooks/step_ramp_test.py scan_train_124 scan_train_138 ...
At line 1023 the classifier has seen every line, so it can fit the tip-radius history.
T1(y): log of the 10th percentile of R = w^2/(4h) over strong bumps in the last W lines
(trace + retrace averaged; W = 8 at 1 nm/px, 4 at 5 nm/px), every 2nd line.
z(y): robust z vs lines 0-96, capped at +-8. Two models are fitted to z after line 96:
  step: flat at b, then jumps at line c to level a          (3 numbers)
  ramp: flat at b, rises linearly from c over L lines to a  (4 numbers, L >= 10)
For each candidate c and L the best levels come from least squares; the fit uses a
5-line running median of z and absolute errors (robust to spikes). Reported: best L
(ramp length in lines), error ratio ramp/step (< 1: ramp explains it better), and
the change point c. The true onset is NOT used. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def radii(z, P):
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < P: continue
        lv = h - prom / 2
        lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
        if lb.size and rb.size: out.append(((k + 1 + rb[0]) - lb[-1]) ** 2 / (4 * prom))
    return out

def fit(ys, v, ramp_lengths):
    best = {}
    for c in ys[(ys > 100) & (ys < ys.max() - 20)][::2]:
        for L in ramp_lengths:
            g = np.clip((ys - c) / max(L, 1), 0, 1) if L > 0 else (ys >= c).astype(float)
            A = np.vstack([np.ones_like(g), g]).T
            coef, *_ = np.linalg.lstsq(A, v, rcond=None)
            err = np.mean(np.abs(v - A @ coef))
            key = 'step' if L == 0 else 'ramp'
            if key not in best or err < best[key][0]: best[key] = (err, c, L, coef[1])
    return best

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    W = 8 if pix == 1 else 4
    lines = list(range(0, 1024, 2))
    R = {y: radii(z[y], P) for y in lines}
    ys, v = [], []
    for y in lines:
        pool = [x for yy in lines if y - W < yy <= y for x in R[yy]]
        if len(pool) >= 3: ys.append(y); v.append(np.log(np.percentile(pool, 10)))
    ys = np.array(ys); v = np.array(v)
    b = v[ys < 97]
    if b.size < 8: print(f"{sid} c{cls}: too few bumps in lines 0-96"); continue
    zz = np.clip((v - np.median(b)) / max(1.4826 * np.median(np.abs(b - np.median(b))), 0.02), -8, 8)
    zm = np.array([np.median(zz[max(0, i - 2):i + 3]) for i in range(zz.size)])
    keep = ys >= 97
    best = fit(ys[keep], zm[keep], [0, 10, 20, 40, 80, 160, 320])
    s, rr = best['step'], best['ramp']
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | rise {s[3]:+.1f} | step at {s[1]} err {s[0]:.2f} | best ramp L={rr[2]:3d} at {rr[1]} err {rr[0]:.2f} | ratio {rr[0]/s[0]:.2f} | {str(tp)[:65]}", flush=True)
