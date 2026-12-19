"""Flat-top test (T9) for damage_notes.md: flat-ended fracture vs blunting.
Usage: python notebooks/flat_top_test.py scan_train_149 scan_train_025 ...
A flat-ended (plateau) fractured tip prints its flat end onto the top of every bump.
For any rounded dome, the width near the top and the width further down have a fixed
ratio, whatever the dome's size (a blunt tip makes domes bigger, not flatter):
width at depth d below a circle's top = 2*sqrt(2*rho*d), so the ratio depends only on the
two depths. Flatness = (width within max(3*noise, 2% of the height) of the top) /
(width 30% below the top), prominence-weighted over strong peaks in the last W lines.
Trace + retrace averaged. Prints median z after onset+50 (clean: after line 200, with the
share of lines with z > 3). NumPy only."""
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
        out.append((prom, (j1 - j0 + 1) / (xr - xl)))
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
    ys, v = [], []
    for y in lines:
        if y < W: continue
        st = [p for yy in lines if y - W < yy <= y for p in pk[yy] if p[0] >= Pbig]
        if len(st) < 2: continue
        w = np.array([p[0] for p in st]); ys.append(y); v.append(np.sum(w * [p[1] for p in st]) / w.sum())
    ys = np.array(ys); v = np.array(v); zz = rz(ys, v)
    sel = ys >= (on + 50 if on >= 0 else 200)
    tp = json.loads(str(d['tip_params']))
    extra = f" | lines z>3: {np.mean(zz[sel] > 3):.0%}" if on < 0 else ""
    print(f"{sid} c{cls} {pix:.0f}nm | flatness {np.nanmedian(v[ys<97]):.2f} -> {np.nanmedian(v[sel]):.2f}  median z {np.nanmedian(zz[sel]):+5.1f}{extra} | {str(tp)[:70]}", flush=True)
