"""Width-jump test (T10): fracture (all bumps widen in one line) vs blunting (slow growth).
Usage: python notebooks/width_jump_test.py scan_train_124 scan_train_138 ...
Each bump is compared with ITSELF on the previous line (overlapping position), so the
sample's own changes drop out. Per pair of neighbouring lines (trace + retrace averaged):
dw = change in half-height width of each matched bump (px). Line statistic J(y) = share
of matched bumps that widened by >= max(2 px, 15% of their width) minus the share that
narrowed by as much (a fracture makes all of them widen at once). Baseline: J on lines
1-96 -> mean and spread. Reported: the largest z of J after line 96, the line where it
happens, and the number of lines with z > 4 (a step gives a few, a ramp none).
The true onset is printed only for checking; it is not used. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def bumps(z, P):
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
        if lb.size and rb.size: out.append((lb[-1], k + 1 + rb[0]))
    return out

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    J = np.full(1024, np.nan); prev = bumps(z[0], P)
    for y in range(1, 1024):
        cur = bumps(z[y], P); up = down = m = 0
        for (a, b) in cur:
            for (a0, b0) in prev:
                if a < b0 and a0 < b:                       # overlapping: same bump
                    w, w0 = b - a, b0 - a0; thr = max(2, 0.15 * w0)
                    m += 1
                    if w - w0 >= thr: up += 1
                    elif w0 - w >= thr: down += 1
                    break
        if m >= 2: J[y] = (up - down) / m
        prev = cur
    base = J[1:97][np.isfinite(J[1:97])]
    if base.size < 20: print(f"{sid} c{cls}: too few matched bumps in lines 0-96"); continue
    mu, sd = base.mean(), max(base.std(), 0.05)
    zz = (J - mu) / sd
    after = np.arange(1024) >= 97
    zz_a = np.where(after & np.isfinite(zz), zz, -99)
    ymax = int(np.argmax(zz_a)); n4 = int(np.sum(zz_a > 4))
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | largest jump z {zz_a[ymax]:5.1f} at line {ymax:4d} | lines z>4: {n4:3d} | {str(tp)[:60]}", flush=True)
