"""Grating change-speed test (T7b) for damage_notes.md: blunting (gradual) vs
debris/fracture (instant) on gratings.
Usage: python notebooks/grating_speed_test.py scan_train_029 scan_train_134 ...
On a grating every line crosses the same ridges, so the edge positions and the trench
depth can be followed line by line with almost no sample noise. For every line after
96 (trace + retrace averaged): L, R = median shift of left/right ridge edges vs lines
0-96 (px), depth = (90th - 10th percentile) / baseline. Change signal c(y) = |L| + |R|
+ 20 * (1 - depth), smoothed with a 9-line running median. Final change = median of the
last 100 lines. 'rise' = lines between first reaching 10% and 90% of the final change.
Uses the whole scan (the class is decided at line 1023), never the true onset.
Also prints final L, R, depth and edge asymmetry |L+R|/(|L|+|R|). NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def crossings(s, mid):
    a = s - mid
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    i = i[(i > 2) & (i < s.size - 3)]
    x = i + a[i] / (a[i] - a[i + 1]); up = a[i + 1] > a[i]
    return x[up], x[~up]

def match(x, ref):
    if not x.size or not ref.size: return np.nan
    dd = x[:, None] - ref[None, :]; j = np.argmin(np.abs(dd), 1); m = dd[np.arange(x.size), j]
    period = np.median(np.diff(ref)) if ref.size > 2 else 50
    m = m[np.abs(m) < period / 2]
    return np.median(m) if m.size else np.nan

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    S = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, 'same'), 1, z)
    base = np.median(S[:97], 0); lo, hi = np.percentile(base, 10), np.percentile(base, 90)
    ref_r, ref_f = crossings(base, (lo + hi) / 2); depth0 = hi - lo
    Ls, Rs, D = np.full(1024, np.nan), np.full(1024, np.nan), np.full(1024, np.nan)
    for y in range(97, 1024):
        l, h = np.percentile(S[y], 10), np.percentile(S[y], 90)
        rr, ff = crossings(S[y], (l + h) / 2)
        Ls[y], Rs[y], D[y] = match(rr, ref_r), match(ff, ref_f), (h - l) / depth0
    c = np.nan_to_num(np.abs(Ls)) + np.nan_to_num(np.abs(Rs)) + 20 * (1 - np.nan_to_num(D, nan=1))
    c[:97] = 0
    cs = np.array([np.median(c[max(97, y - 4):y + 5]) for y in range(1024)]); cs[:97] = 0
    final = np.median(cs[-100:])
    if final < 1:
        print(f"{sid} c{cls} {pix:.0f}nm | no clear change (final {final:.2f})"); continue
    y10 = int(np.argmax(cs >= 0.1 * final)); y90 = int(np.argmax(cs >= 0.9 * final))
    Lf, Rf, Df = np.nanmedian(Ls[-100:]), np.nanmedian(Rs[-100:]), np.nanmedian(D[-100:])
    asym = abs(Lf + Rf) / (abs(Lf) + abs(Rf) + 1e-9)
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | rise {y90 - y10:4d} lines (10%: line {y10}) | final L {Lf:+.1f} R {Rf:+.1f} depth {Df:.2f} asym {asym:.2f} | {str(tp)[:60]}", flush=True)
