"""Line-by-line alarm check of T4b (weaker-partner rate) and T8a (pore hole tilt) for
damage_notes.md: what is the highest value each reaches on CLEAN scans (that sets tau),
and when do damaged scans cross it?
Usage: python notebooks/alarm_check.py OUT.csv scan_train_000 scan_train_001 ...
Streaming, causal: at line y only lines <= y are used. Trace + retrace averaged.
T4b(y) = partner rate over the last W lines minus the rate in lines 0-96
         (W = 60 at 1 nm/px, 30 at 5 nm/px; needs >= 20 strong peaks in the window).
T8a(y) = share of same-direction hole-centre shifts over the last W lines (>= 20 shifts).
Peaks use a fast approximation of prominence: height above the higher of the minima
within 45 nm on each side. Writes one row per scan: id, class, onset, then for each
number its max over lines 103-1023 and the first line >= 103 where it exceeds each of
a few levels. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view as swv
C = Path('cache/rows')
LEV4 = [0.15, 0.2, 0.25, 0.3, 0.4]
LEV8 = [0.7, 0.75, 0.8, 0.85, 0.9]

def peak_list(s, w):
    n = s.size
    pad = np.pad(s, w, mode='edge')
    win = swv(pad, w + 1)                          # windows of length w+1
    left_min = win[:n].min(1); right_min = win[w:w + n].min(1)
    loc = np.zeros(n, bool); loc[1:-1] = (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])
    prom = s - np.maximum(left_min, right_min)
    k = np.flatnonzero(loc)
    return k, prom[k]

def runs(row, thr):
    m = np.concatenate([[0], (row < -thr).astype(int), [0]]); d = np.diff(m)
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]; keep = (e - s) >= 2
    return s[keep], e[keep]

def scan(sid):
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    S = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, 'same'), 1, z)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    w = max(int(round(45 / pix)), 3); dmin, dmax = 5 / pix, 45 / pix
    W = 60 if pix == 1 else 30
    thr = max(0.25 * abs(np.percentile(z[:97], 0.5)), 1.0)
    # per-line raw counts
    pk = [peak_list(S[y], w) for y in range(1024)]
    base_proms = np.concatenate([p for _, p in pk[:97]])
    base_proms = base_proms[base_proms >= P]
    Pbig = max(3 * P, 0.3 * np.percentile(base_proms, 95)) if base_proms.size else 3 * P
    ns = np.zeros(1024); npart = np.zeros(1024); pos = np.zeros(1024); neg = np.zeros(1024)
    prev = runs(z[0], thr)
    for y in range(1024):
        k, p = pk[y]; keep = p >= P; k, p = k[keep], p[keep]
        for x, pp in zip(k, p):
            if pp < Pbig: continue
            ns[y] += 1
            dd = np.abs(k - x)
            if np.any((p >= 0.2 * pp) & (p <= 0.85 * pp) & (dd >= dmin) & (dd <= dmax)): npart[y] += 1
        if y:
            cur = runs(z[y], thr)
            for s1, e1 in zip(*cur):
                for s0, e0 in zip(*prev):
                    if s1 < e0 and s0 < e1:
                        if min(e1 - s1, e0 - s0) >= 0.5 * max(e1 - s1, e0 - s0):
                            sh = (s1 + e1) / 2 - (s0 + e0) / 2
                            if sh > 0: pos[y] += 1
                            elif sh < 0: neg[y] += 1
                        break
            prev = cur
    base_rate = npart[:97].sum() / max(ns[:97].sum(), 1)
    t4 = np.full(1024, np.nan); t8 = np.full(1024, np.nan)
    for y in range(103, 1024):
        a = max(0, y - W + 1)
        n_ = ns[a:y + 1].sum()
        if n_ >= 20 and ns[:97].sum() >= 20: t4[y] = npart[a:y + 1].sum() / n_ - base_rate
        pp_, nn_ = pos[a:y + 1].sum(), neg[a:y + 1].sum()
        if pp_ + nn_ >= 20: t8[y] = max(pp_, nn_) / (pp_ + nn_)
    def first(v, lev):
        i = np.flatnonzero(np.nan_to_num(v, nan=-9) > lev)
        return int(i[0]) if i.size else -1
    return [sid, cls, on, pix, np.nanmax(t4) if np.isfinite(t4).any() else np.nan] + [first(t4, l) for l in LEV4] + \
           [np.nanmax(t8) if np.isfinite(t8).any() else np.nan] + [first(t8, l) for l in LEV8]

out = open(sys.argv[1], 'a')
for sid in sys.argv[2:]:
    row = scan(sid)
    out.write(','.join(str(round(v, 3)) if isinstance(v, float) else str(v) for v in row) + '\n'); out.flush()
    print(row[0], row[1], 'T4b max', round(row[4], 2) if row[4] == row[4] else 'nan', 'T8a max', round(row[10], 2) if row[10] == row[10] else 'nan', flush=True)
