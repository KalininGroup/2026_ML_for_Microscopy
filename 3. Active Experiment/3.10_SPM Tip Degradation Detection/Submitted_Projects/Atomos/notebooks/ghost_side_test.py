"""T4b ghost-side test for damage_notes.md: separate double-tip copies on thin features
(fibres, DNA). Usage: python notebooks/ghost_side_test.py scan_train_031 scan_train_066 ...
A separate double-tip copy is always WEAKER than its feature (the second point is lower)
and always on the SAME SIDE (same offset for every feature). Natural neighbours (other
fibres) are on both sides in random order. Per line (trace + retrace averaged): for each
strong peak, find the nearest weaker peak (prominence 20-85% of it) 5-45 nm away on the
left and on the right; count partners on each side. Over a block of lines: partner rate
(partners per strong peak) and side bias |nL - nR| / (nL + nR). Blocks: lines 0-96 and
onset+50 .. onset+250 (clean: 500-700). No fixed distance is needed, so fibres at any
angle count. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def peaks(z, P):
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    xs, ps = [], []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom >= P: xs.append(k); ps.append(prom)
    return np.array(xs), np.array(ps)

def block(z, y0, y1, P, Pbig, pix):
    nL = nR = ns = 0
    dmin, dmax = 5 / pix, 45 / pix
    for y in range(y0, y1):
        xs, ps = peaks(z[y], P)
        for x, p in zip(xs, ps):
            if p < Pbig: continue
            ns += 1
            d = xs - x
            weak = (ps >= 0.2 * p) & (ps <= 0.85 * p) & (np.abs(d) >= dmin) & (np.abs(d) <= dmax)
            if not weak.any(): continue
            dl = d[weak & (d < 0)]; dr = d[weak & (d > 0)]
            if dl.size and (not dr.size or -dl.max() < dr.min()): nL += 1
            elif dr.size: nR += 1
    if ns < 10: return np.nan, np.nan, ns
    return (nL + nR) / ns, abs(nL - nR) / max(nL + nR, 1), ns

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    allp = np.concatenate([peaks(z[y], P)[1] for y in range(0, 97, 2)])
    Pbig = max(3 * P, 0.3 * np.percentile(allp, 95)) if allp.size else 3 * P
    a0 = min(on + 50, 800) if on >= 0 else 500
    b = block(z, 0, 97, P, Pbig, pix); a = block(z, a0, a0 + 200, P, Pbig, pix)
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm | partners/strong peak {b[0]:.2f} -> {a[0]:.2f} | side bias {b[1]:.2f} -> {a[1]:.2f} (strong peaks {b[2]}/{a[2]}) | {str(tp)[:60]}", flush=True)
