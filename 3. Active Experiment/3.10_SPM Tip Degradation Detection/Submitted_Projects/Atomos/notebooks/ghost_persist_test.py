"""T4c: weaker-partner rate counting only PARALLEL partners (Eryn, scan 043).
Usage: python notebooks/ghost_persist_test.py scan_train_043 scan_train_072 ...
A double-tip (or debris) copy is the same fibre shifted, so it stays at the SAME distance
from its fibre on every line. Natural look-alikes (two fibres meeting in a narrow V, or
crossing at a shallow angle) have a distance that keeps changing. Per line (trace +
retrace averaged): each strong peak's nearest weaker partner (20-85% of its prominence,
5-45 nm away) has a signed distance d. A partner counts only if it has been followed for
>= L consecutive lines (10 at 1 nm/px, 6 at 5 nm/px): on each previous line there was a strong peak within 12 px (4 at 5 nm/px; the fibre may move sideways) whose
partner's signed distance was within 1.5 px of d. Streaming (only past lines).
Prints the block partner rate (lines 0-96 vs onset+50..+250) and the line-by-line maximum
of (rate over the last W lines - baseline rate) for lines >= 103. NumPy only."""
import sys, json
import numpy as np
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view as swv
C = Path('cache/rows')

def peak_list(s, w, P):
    n = s.size; pad = np.pad(s, w, mode='edge'); win = swv(pad, w + 1)
    prom = s - np.maximum(win[:n].min(1), win[w:w + n].min(1))
    loc = np.zeros(n, bool); loc[1:-1] = (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])
    k = np.flatnonzero(loc & (prom >= P)); return k, prom[k]

def run(sid, L=None):
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    if L is None: L = 10 if pix == 1 else 6
    XTOL = 12 if pix == 1 else 4
    z = (t + r) / 2; z = z - np.median(z, 1, keepdims=True)
    S = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, 'same'), 1, z)
    noise = 1.4826 * np.median(np.abs(np.diff(z[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    w = max(int(round(45 / pix)), 3); dmin, dmax = 5 / pix, 45 / pix
    pk = [peak_list(S[y], w, P) for y in range(1024)]
    bp = np.concatenate([p for _, p in pk[:97]])
    Pbig = max(3 * P, 0.3 * np.percentile(bp, 95)) if bp.size else 3 * P
    ns = np.zeros(1024); npar = np.zeros(1024)
    prev = []                                    # list of (x_strong, signed d, run length)
    for y in range(1024):
        k, p = pk[y]; cur = []
        for x, pp in zip(k, p):
            if pp < Pbig: continue
            ns[y] += 1
            dd = k - x
            m = (p >= 0.2 * pp) & (p <= 0.85 * pp) & (np.abs(dd) >= dmin) & (np.abs(dd) <= dmax)
            if not m.any(): continue
            dsel = dd[m][np.argmin(np.abs(dd[m]))]
            run_len = 1
            for (x0, d0, n0) in prev:
                if abs(x - x0) <= XTOL and abs(dsel - d0) <= 1.5: run_len = n0 + 1; break
            cur.append((x, dsel, run_len))
            if run_len >= L: npar[y] += 1
        prev = cur
    W = 60 if pix == 1 else 30
    base = npar[:97].sum() / max(ns[:97].sum(), 1)
    a0 = min(on + 50, 800) if on >= 0 else 500
    block_after = npar[a0:a0 + 200].sum() / max(ns[a0:a0 + 200].sum(), 1)
    mx = -1; ymx = -1; first = -1
    for y in range(103, 1024):
        a = max(0, y - W + 1); n_ = ns[a:y + 1].sum()
        if n_ >= 20 and ns[:97].sum() >= 20:
            v = npar[a:y + 1].sum() / n_ - base
            if v > mx: mx, ymx = v, y
    return cls, on, pix, base, block_after, mx, ymx

for sid in sys.argv[1:]:
    cls, on, pix, b, a, mx, ymx = run(sid)
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | parallel-partner rate {b:.2f} -> {a:.2f} | line-by-line max rise {mx:.2f} at line {ymx}", flush=True)
