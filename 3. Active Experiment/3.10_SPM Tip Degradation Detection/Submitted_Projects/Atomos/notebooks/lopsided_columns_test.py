"""T5c: lopsidedness down the columns (top vs bottom of each bead), for double tips
whose offset is mostly up/down (113, 097, 137), which T5 (left vs right) can't see.
Usage: python notebooks/lopsided_columns_test.py scan_train_113 scan_train_069 ...
Same measurement as T5 v2 (strong peaks, centre of the top, widths 30% below the top,
|w_top - w_bottom| / (w_top + w_bottom), prominence-weighted), applied to each column
of a block of lines instead of each line. Blocks: lines 0-96 (baseline) and
onset+50 .. onset+250 (clean: 500-700). Trace + retrace averaged; each line's median
removed. Prints the block values and the share of strong column-peaks found.
Uses only lines already seen within each block, so a detector can run it on the last
N lines. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def peaks(z, P, noise):
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < P: continue
        lv = h - 0.3 * prom
        lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
        if not lb.size or not rb.size: continue
        xl = lb[-1]; xr = k + 1 + rb[0]
        top = h - max(3 * noise, 0.02 * prom)
        j0 = k
        while j0 > xl and s[j0 - 1] >= top: j0 -= 1
        j1 = k
        while j1 < xr and s[j1 + 1] >= top: j1 += 1
        c = (j0 + j1) / 2
        out.append((prom, abs((c - xl) - (xr - c)) / (xr - xl), (c - xl) - (xr - c)))
    return out

def block_value(z, P, Pbig, noise, step):
    pk = []
    for x in range(0, z.shape[1], step):            # every 'step'-th column
        pk += [p for p in peaks(z[:, x], P, noise) if p[0] >= Pbig]
    if len(pk) < 5: return np.nan, np.nan, len(pk)
    w = np.array([p[0] for p in pk])
    size = float(np.sum(w * [p[1] for p in pk]) / w.sum())
    signed = float(np.sum(w * [p[2] for p in pk]) / w.sum())   # + = wider above the top
    return size, signed, len(pk)

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    hi = np.percentile(z[:97], 99.5)
    Pbig = max(3 * P, 0.3 * hi)
    step = 2 if pix == 1 else 1
    a0 = min(on + 50, 800) if on >= 0 else 500
    b = block_value(z[:97], P, Pbig, noise, step)
    a = block_value(z[a0:a0 + 200], P, Pbig, noise, step)
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm | top/bottom lopsided {b[0]:.3f} -> {a[0]:.3f} (signed {b[1]:+.1f} -> {a[1]:+.1f} px; peaks {b[2]}/{a[2]}) | {str(tp)[:60]}", flush=True)
