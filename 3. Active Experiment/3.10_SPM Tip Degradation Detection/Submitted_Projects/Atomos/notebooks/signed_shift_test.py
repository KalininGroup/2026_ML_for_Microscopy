"""T5s: SIGNED lopsidedness in pixels, for big smooth features (bacteria) where a merged
double-tip copy adds only a thin sliver on one side of every rod.
Usage: python notebooks/signed_shift_test.py scan_train_103 scan_train_027 ...
For each strong peak (trace + retrace averaged), find the centre of its top and the
half-height crossings on both sides; signed shift = (centre - left edge) - (right edge -
centre) in px (positive = wider on the left). Natural slants of rods make this random in
sign; a double tip pushes every rod the same way, so the MEAN over many rods moves
away from 0. Done along lines (left/right) and along columns of the block (top/bottom).
Prints the mean, its standard error and the t-value (mean / SE) for lines 0-96 and for
onset+50 .. onset+250 (clean: 500-700). NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def shifts(prof, P, Pbig, noise, level=0.5):
    s = np.convolve(prof, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < Pbig: continue
        lv = h - level * prom
        lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
        if not lb.size or not rb.size: continue
        xl = lb[-1]; xr = k + 1 + rb[0]
        top = h - max(3 * noise, 0.02 * prom)
        j0 = k
        while j0 > xl and s[j0 - 1] >= top: j0 -= 1
        j1 = k
        while j1 < xr and s[j1 + 1] >= top: j1 += 1
        c = (j0 + j1) / 2
        out.append((c - xl) - (xr - c))
    return out

def stat(v):
    v = np.asarray(v, float)
    if v.size < 10: return np.nan, np.nan, np.nan, v.size
    m = v.mean(); se = v.std(ddof=1) / np.sqrt(v.size)
    return m, se, m / se, v.size

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    Pbig = max(3 * P, 0.3 * np.percentile(z[:97], 99.5))
    a0 = min(on + 50, 800) if on >= 0 else 500
    res = []
    for y0, y1 in ((0, 97), (a0, a0 + 200)):
        rows = [s for y in range(y0, y1, 2) for s in shifts(z[y], P, Pbig, noise)]
        cols = [s for x in range(0, 1024, 4) for s in shifts(z[y0:y1, x], P, Pbig, noise)]
        res.append((stat(rows), stat(cols)))
    tp = json.loads(str(d['tip_params']))
    f = lambda s: f"{s[0]:+5.1f}px t{s[2]:+5.1f} (n{s[3]})"
    print(f"{sid} c{cls} {pix:.0f}nm | left/right: {f(res[0][0])} -> {f(res[1][0])} | top/bottom: {f(res[0][1])} -> {f(res[1][1])} | {str(tp)[:55]}", flush=True)
