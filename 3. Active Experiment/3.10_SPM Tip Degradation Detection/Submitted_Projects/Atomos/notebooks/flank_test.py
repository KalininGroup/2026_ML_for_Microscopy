"""T11 lower-flank slope (blind-tip idea) for tall round features (beads, bacteria).
Usage: python notebooks/flank_test.py scan_train_022 scan_train_069 ...
Below a round feature's widest point (its 'equator') the tip can't reach under it, so
the lower part of every tall bump's image is drawn by the SIDE OF THE TIP: its shape is
the tip's shape, whatever the feature's size. A blunter tip makes that lower flank
slope more gently. Per strong bump (trace + retrace averaged): horizontal distance
between the 45% and 5% height crossings on each side (px * nm/px), divided by the
height difference (0.4 * prominence, nm) -> flank slope dx/dh (nm per nm; 0 = vertical).
Per block: median over bumps and both sides. Blocks: lines 0-96 and onset+50 .. +250
(clean: 500-700). Also prints the 5-95% spread across bumps (how size-independent it is).
NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def flanks(z, P, Pbig, pix):
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        lo = max(s[l0:k + 1].min(), s[k:r0 + 1].min()); prom = h - lo
        if prom < Pbig: continue
        for side in (-1, 1):
            seg = s[l0:k + 1][::-1] if side < 0 else s[k:r0 + 1]          # from the top outwards
            a45 = np.where(seg < lo + 0.45 * prom)[0]; a05 = np.where(seg < lo + 0.05 * prom)[0]
            if a45.size and a05.size and a05[0] > a45[0]:
                out.append((a05[0] - a45[0]) * pix / (0.4 * prom))
    return out

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    Pbig = max(3 * P, 0.3 * np.percentile(z[:97], 99.5))
    a0 = min(on + 50, 800) if on >= 0 else 500
    b = [f for y in range(0, 97) for f in flanks(z[y], P, Pbig, pix)]
    a = [f for y in range(a0, a0 + 200) for f in flanks(z[y], P, Pbig, pix)]
    tp = json.loads(str(d['tip_params']))
    if len(b) < 10 or len(a) < 10: print(f"{sid} c{cls}: too few tall bumps ({len(b)}/{len(a)})"); continue
    print(f"{sid} c{cls} {pix:.0f}nm | flank slope {np.median(b):.2f} -> {np.median(a):.2f} (x{np.median(a)/np.median(b):.2f}) | spread before {np.percentile(b,10):.2f}-{np.percentile(b,90):.2f} | n {len(b)}/{len(a)} | {str(tp)[:50]}", flush=True)
