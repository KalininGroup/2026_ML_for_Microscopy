"""Pore hole-tilt test (T8) for damage_notes.md.
Usage: python notebooks/pore_shape_test.py scan_train_047 scan_train_074 ...
A double tip images each hole as the overlap of the hole and its shifted copy: a lens
tilted the same way for every hole. A round hole's centre stays in the same column from
line to line; a tilted lens's centre slides sideways by the same amount every line.
For each pair of neighbouring lines (trace + retrace averaged), every hole cross-section
(run of pixels well below the surface) is matched to the overlapping one on the next line
and the centre shift (px per line) is recorded. Reported for lines 0-96 and for
onset+50 .. onset+250: the median shift (signed: same direction for every hole = tilt),
the share of shifts with that same sign, hole cross-sections per line, and the median width/height of whole holes (round ~1;
a sideways offset narrows holes but keeps their height). NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def runs(row, thr):
    m = np.concatenate([[0], (row < -thr).astype(int), [0]]); dd = np.diff(m)
    s = np.where(dd == 1)[0]; e = np.where(dd == -1)[0]
    keep = (e - s) >= 2
    return s[keep], e[keep]

def block_shifts(z, y0, y1, thr):
    sh = []; nrun = 0
    prev = runs(z[y0], thr)
    for y in range(y0 + 1, y1):
        cur = runs(z[y], thr); nrun += len(cur[0])
        for s1, e1 in zip(*cur):
            for s0, e0 in zip(*prev):
                if s1 < e0 and s0 < e1:                       # overlapping: same hole
                    # skip the very top/bottom of a hole, where width changes fast
                    if min(e1 - s1, e0 - s0) >= 0.5 * max(e1 - s1, e0 - s0):
                        sh.append((s1 + e1) / 2 - (s0 + e0) / 2)
                    break
        prev = cur
    sh = np.array(sh)
    if sh.size < 20: return np.nan, np.nan, nrun / max(y1 - y0, 1), sh.size
    med = float(np.median(sh))
    same = float(np.mean(np.sign(sh[sh != 0]) == np.sign(med))) if med != 0 and (sh != 0).any() else 0.5
    return med, same, nrun / (y1 - y0), sh.size

def block_aspect(z, y0, y1, thr):
    """Follow each hole down the lines (overlapping runs); for holes that start and end
    inside the block, width (widest run, px) / height (lines). Round hole ~1."""
    open_ = []; done = []
    for y in range(y0, y1):
        s_, e_ = runs(z[y], thr); new = []
        for s1, e1 in zip(s_, e_):
            hit = None
            for h in open_:
                if s1 < h['e'] and h['s'] < e1: hit = h; break
            if hit is None:
                new.append({'s': s1, 'e': e1, 'top': y, 'w': e1 - s1, 'cut': y == y0})
            else:
                open_.remove(hit); hit.update(s=s1, e=e1, w=max(hit['w'], e1 - s1)); new.append(hit)
        for h in open_:                                   # holes that ended on the previous line
            if not h['cut'] and h['w'] >= 3: done.append(h['w'] / max(y - h['top'], 1))
        open_ = new
    return (float(np.median(done)), len(done)) if len(done) >= 3 else (np.nan, len(done))

for sid in sys.argv[1:]:
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    thr = max(0.25 * abs(np.percentile(z[:97], 0.5)), 1.0)
    b = block_shifts(z, 0, 97, thr)
    a0 = min(on + 50, 900) if on >= 0 else 500
    a = block_shifts(z, a0, min(a0 + 200, 1024), thr)
    ab = block_aspect(z, 0, 97, thr); aa = block_aspect(z, a0, min(a0 + 200, 1024), thr)
    tp = json.loads(str(d['tip_params']))
    print(f"{sid} | width/height {ab[0]:.2f} -> {aa[0]:.2f} (holes {ab[1]}/{aa[1]})")
    print(f"   {sid} c{cls} {pix:.0f}nm on{on:4d} | centre shift/line {b[0]:+.2f} -> {a[0]:+.2f} px | same direction {b[1]:.2f} -> {a[1]:.2f} | cross-sections/line {b[2]:.1f} -> {a[2]:.1f} (n {b[3]}/{a[3]}) | {str(tp)[:55]}", flush=True)
