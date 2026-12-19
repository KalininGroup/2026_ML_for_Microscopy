"""T5 lopsidedness, version 1 vs version 2, for damage_notes.md.
Usage: python notebooks/lopsided_v2_test.py scan_train_036 scan_train_070 ...
v1 (as tested 17 Dec night): left/right widths 30% below the top, measured from the
single highest pixel. v2: measured from the CENTRE of the top (the middle of the run of
pixels within max(3*noise, 2% of the bump height) of the top), so a flat-topped bump
(flat-ended fracture) is not called lopsided just because noise picks a random 'highest'
pixel along its plateau. Prints median z after onset+50 (clean: after line 200, with
the share of lines with z > 3). Trace + retrace averaged. NumPy only."""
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
        a1 = abs((k - xl) - (xr - k)) / (xr - xl)                     # v1: from the highest pixel
        top = h - max(3 * noise, 0.02 * prom)                          # v2: centre of the top run
        j0 = k
        while j0 > xl and s[j0 - 1] >= top: j0 -= 1
        j1 = k
        while j1 < xr and s[j1 + 1] >= top: j1 += 1
        c = (j0 + j1) / 2
        a2 = abs((c - xl) - (xr - c)) / (xr - xl)
        out.append((prom, a1, a2))
    return out

def rz(ys, v):
    b = v[(ys < 97) & np.isfinite(v)]
    if b.size < 8: return np.full_like(v, np.nan)
    med = np.median(b); mad = 1.4826 * np.median(np.abs(b - med))
    return np.clip((v - med) / max(mad, 0.02), -5, 5)

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    W = 8 if pix == 1 else 4
    lines = list(range(0, 97)) + list(range(100, 1024, 3))
    pk = {y: peaks(z[y], P, noise) for y in lines}
    allp = [p[0] for y in lines if y < 97 for p in pk[y]]
    Pbig = max(3 * P, 0.3 * np.percentile(allp, 95)) if allp else 3 * P
    ys, v1, v2 = [], [], []
    for y in lines:
        if y < W: continue
        st = [p for yy in lines if y - W < yy <= y for p in pk[yy] if p[0] >= Pbig]
        if len(st) < 2: continue
        w = np.array([p[0] for p in st])
        ys.append(y); v1.append(np.sum(w * [p[1] for p in st]) / w.sum()); v2.append(np.sum(w * [p[2] for p in st]) / w.sum())
    ys = np.array(ys); z1 = rz(ys, np.array(v1)); z2 = rz(ys, np.array(v2))
    sel = ys >= (on + 50 if on >= 0 else 200)
    tp = json.loads(str(d['tip_params']))
    extra = f" | lines z>3: v1 {np.mean(z1[sel] > 3):.0%} v2 {np.mean(z2[sel] > 3):.0%}" if on < 0 else ""
    print(f"{sid} c{cls} {pix:.0f}nm | median z v1 {np.nanmedian(z1[sel]):+5.1f}  v2 {np.nanmedian(z2[sel]):+5.1f}{extra} | {str(tp)[:60]}", flush=True)
