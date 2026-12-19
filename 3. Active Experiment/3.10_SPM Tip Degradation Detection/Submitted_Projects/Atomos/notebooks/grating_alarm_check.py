"""T7 grating edges, line by line (alarm check), for damage_notes.md.
Usage: python notebooks/grating_alarm_check.py scan_train_082 scan_train_081 ...
Causal: per line (trace + retrace averaged, 3-px smoothing), level = midpoint of the
line's own 10th and 90th percentiles; rising/falling crossings matched to the same
edges of the median of lines 0-96; E(y) = max(|median left-edge shift|, |median
right-edge shift|) in px, then the median of E over the last 9 lines (kills one-line
glitches). Prints the max over lines 103-1023 (clean: sets tau) and the first line
where it exceeds 1 / 2 / 3 px. Only meaningful on gratings (use Adry's gate). NumPy only."""
import sys
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def crossings(s, mid):
    a = s - mid; i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    i = i[(i > 2) & (i < s.size - 3)]; x = i + a[i] / (a[i] - a[i + 1]); up = a[i + 1] > a[i]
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
    rr0, ff0 = crossings(base, (lo + hi) / 2)
    E = np.full(1024, np.nan)
    for y in range(1024):
        l, h = np.percentile(S[y], 10), np.percentile(S[y], 90)
        rr, ff = crossings(S[y], (l + h) / 2)
        a, b = match(rr, rr0), match(ff, ff0)
        E[y] = np.nanmax([abs(a) if a == a else 0, abs(b) if b == b else 0])
    Em = np.array([np.median(E[max(0, y - 8):y + 1]) for y in range(1024)])
    mx = np.max(Em[103:])
    first = [int(103 + np.argmax(Em[103:] > lev)) if (Em[103:] > lev).any() else -1 for lev in (1, 2, 3)]
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | max edge shift {mx:5.2f} px | first >1/2/3 px: {first[0]}/{first[1]}/{first[2]}", flush=True)
