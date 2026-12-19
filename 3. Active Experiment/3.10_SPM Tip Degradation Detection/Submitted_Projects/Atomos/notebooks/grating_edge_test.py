"""Grating edge test for damage_notes.md (gratings: stripes run down the image).
Usage: python notebooks/grating_edge_test.py scan_train_112 scan_train_082 ...
On a grating every line crosses the same ridges, so each ridge edge's column can be
compared with the same edge in lines 0-96. Per line (trace + retrace averaged):
find the half-height crossings (rising = left edge of a ridge, falling = right edge),
match each to the nearest baseline crossing, and report how far left edges and right
edges moved (px; negative = moved left), plus how the ridge-to-trench depth changed (10th-90th percentile range)."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def crossings(z, mid):
    s = np.convolve(z, np.ones(3) / 3, 'same')
    a = s - mid
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    i = i[(i > 2) & (i < s.size - 3)]
    x = i + a[i] / (a[i] - a[i + 1])            # sub-pixel position
    rising = a[i + 1] > a[i]
    return x[rising], x[~rising]

def edge_width(z, x, lo, hi, rising):
    """10-90% width around crossing x."""
    s = np.convolve(z, np.ones(3) / 3, 'same'); out = []
    for xc in x:
        k = int(round(xc)); w = 15
        seg = s[max(0, k - w):k + w]
        if seg.size < 2 * w: continue
        if not rising: seg = seg[::-1]
        a10 = lo + 0.1 * (hi - lo); a90 = lo + 0.9 * (hi - lo)
        try:
            i10 = np.where(seg < a10)[0][-1]; i90 = np.where(seg > a90)[0][0]
            out.append(i90 - i10)
        except IndexError:
            pass
    return np.median(out) if out else np.nan

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    base = z[:97]; lo, hi = np.percentile(base, 10), np.percentile(base, 90); mid = (lo + hi) / 2
    R0, F0 = [], []
    for y in range(97):
        rr, ff = crossings(z[y], mid); R0.append(rr); F0.append(ff)
    Rb = np.median(np.concatenate(R0)[:, None] * 0 + 0, 0) if False else None
    ref_r = crossings(np.median(base, 0), mid)[0]; ref_f = crossings(np.median(base, 0), mid)[1]
    def shifts(y):
        lo_y, hi_y = np.percentile(z[y], 10), np.percentile(z[y], 90)
        rr, ff = crossings(z[y], (lo_y + hi_y) / 2)
        def match(x, ref):
            if not x.size or not ref.size: return np.nan
            dd = x[:, None] - ref[None, :]; j = np.argmin(np.abs(dd), 1)
            m = dd[np.arange(x.size), j]
            period = np.median(np.diff(ref)) if ref.size > 2 else 50
            m = m[np.abs(m) < period / 2]
            return np.median(m) if m.size else np.nan
        return match(rr, ref_r), match(ff, ref_f)
    def summary(ys):
        sr, sf, dep = [], [], []
        for y in ys:
            a, b = shifts(y); sr.append(a); sf.append(b)
            dep.append(np.percentile(z[y], 90) - np.percentile(z[y], 10))
        return [np.nanmedian(v) for v in (sr, sf, dep)]
    b = summary(range(10, 97, 3))
    a0 = min(on + 50, 1000) if on >= 0 else 600
    a = summary(range(a0, min(a0 + 150, 1024), 3))
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | left-edge shift {a[0]-b[0]:+5.1f}px  right-edge shift {a[1]-b[1]:+5.1f}px"
          f" | depth {b[2]:.1f} -> {a[2]:.1f} nm ({a[2]/b[2]:.2f}x) | {str(tp)[:70]}", flush=True)
