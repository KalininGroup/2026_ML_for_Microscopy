"""Probe before building: sideways jump of object edges between neighbouring lines.

Run from the repo root: python results/track_a/a5_edge_probe.py [list] [n_scans]
Seen in a5_onset_*.png: at an abrupt tip change every object under the line gets wider by several nm from one
line to the next, while its edges ran smoothly before and after. An object entering or leaving the line does not
do that to an edge that already exists. Per line: objects = runs above a level (10th percentile + 30 % of the
largest relief so far), edges with sub-pixel position; for runs followed over >= AGE lines the outward jump of
each edge against the straight continuation of its last two positions (jl, jr, in nm).
Score per scan: largest value over the scan; recall of damaged scans at the value 5 % of the clean scans reach.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numba
import numpy as np

from copilot.features.build import load
from copilot.official import datasets

AGE, MAXRUN, FIRST = 8, 64, 103
STATS = ("n_aged", "jl_max", "jr_max", "j_med", "j_min")


@numba.njit(cache=True)
def edge_scan(z: np.ndarray, level: np.ndarray, px: float) -> np.ndarray:
    """(n_lines, 5): number of followed runs, largest left / right outward jump, median and smallest of jl + jr."""
    ny, nx = z.shape
    out = np.zeros((ny, 5))
    pa, pb = np.zeros(MAXRUN), np.zeros(MAXRUN)       # edges in the previous line
    pa1, pb1 = np.zeros(MAXRUN), np.zeros(MAXRUN)     # and one line earlier
    page = np.zeros(MAXRUN, np.int64)
    pn = 0
    a, b = np.zeros(MAXRUN), np.zeros(MAXRUN)
    a1, b1 = np.zeros(MAXRUN), np.zeros(MAXRUN)
    age = np.zeros(MAXRUN, np.int64)
    hits = np.zeros(MAXRUN, np.int64)
    js = np.zeros(MAXRUN)
    for y in range(ny):
        lv = level[y]
        row = z[y]
        n = 0
        i = 0
        while i < nx and n < MAXRUN:
            if row[i] > lv:
                j = i
                while j + 1 < nx and row[j + 1] > lv:
                    j += 1
                if j - i >= 2:
                    a[n] = i - (row[i] - lv) / (row[i] - row[i - 1]) if i > 0 else np.nan
                    b[n] = j + (row[j] - lv) / (row[j] - row[j + 1]) if j + 1 < nx else np.nan
                    n += 1
                i = j + 1
            else:
                i += 1
        hits[:pn] = 0
        m = 0
        jl_max = jr_max = 0.0
        for c in range(n):
            lo = a[c] if a[c] == a[c] else 0.0
            hi = b[c] if b[c] == b[c] else nx - 1.0
            match, count = -1, 0
            for p in range(pn):
                plo = pa[p] if pa[p] == pa[p] else 0.0
                phi = pb[p] if pb[p] == pb[p] else nx - 1.0
                if min(hi, phi) > max(lo, plo):
                    match = p
                    count += 1
                    hits[p] += 1
            age[c] = 0
            a1[c], b1[c] = np.nan, np.nan
            if count == 1:
                age[c] = -(match + 1)  # provisional: valid only if the earlier run is hit once
        for c in range(n):
            if age[c] < 0:
                p = -age[c] - 1
                if hits[p] == 1:
                    age[c] = page[p] + 1
                    a1[c], b1[c] = pa[p], pb[p]
                    if age[c] >= AGE:
                        jl = (2 * pa[p] - pa1[p]) - a[c]
                        jr = b[c] - (2 * pb[p] - pb1[p])
                        jl = jl * px if jl == jl else 0.0
                        jr = jr * px if jr == jr else 0.0
                        jl_max, jr_max = max(jl_max, jl), max(jr_max, jr)
                        js[m] = jl + jr
                        m += 1
                else:
                    age[c] = 0
        out[y, 0] = m
        out[y, 1], out[y, 2] = jl_max, jr_max
        if m > 0:
            out[y, 3] = np.median(js[:m])
            out[y, 4] = js[:m].min()
        pn = n
        pa[:n], pb[:n], pa1[:n], pb1[:n], page[:n] = a[:n], b[:n], a1[:n], b1[:n], age[:n]
    return out


def job(arg: tuple[str, int]) -> np.ndarray:
    lab = datasets.label(*arg)
    scan = datasets.generate(lab)
    t, r = scan["height_trace"].astype(np.float64), scan["height_retrace"].astype(np.float64)
    z = np.minimum(t, r + np.median(t - r, axis=1, keepdims=True))
    lo = np.quantile(z, 0.1, axis=1)
    relief = np.maximum.accumulate(np.quantile(z, 0.99, axis=1) - lo)
    return edge_scan(z, lo + 0.3 * relief, float(lab["pixel_size_nm"]))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "tune_sparse"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    F, vis, labels = load(name)
    with ProcessPoolExecutor(10) as pool:
        E = np.stack(list(pool.map(job, [(name, i) for i in range(n)])))
    cls = np.array([lab["degradation_class"] for lab in labels[:n]])
    onset = np.array([lab["onset_line"] for lab in labels[:n]])
    visible = vis[:n].max(axis=1) > 0.3
    print(f"{name}, {n} scans; lines with a followed object: {(E[:, FIRST:, 0] > 0).mean():.2f}")
    stats = {"max(jl, jr)": np.maximum(E[..., 1], E[..., 2]), "min(jl, jr) of the widest": np.minimum(E[..., 1], E[..., 2]),
             "median jl + jr": E[..., 3], "smallest jl + jr": E[..., 4]}
    for title, s in stats.items():
        top = s[:, FIRST:].max(axis=1)
        thr = np.quantile(top[cls == 0], 0.95)
        row = []
        for c in (1, 2, 3, 4):
            sel = (cls == c) & visible
            at = np.array([s[i, onset[i]:onset[i] + 2].max() for i in np.flatnonzero(sel)])
            row.append(f"c{c}: {(top[sel] > thr).mean():.2f} (at onset {(at > thr).mean():.2f})")
        print(f"  {title:>26}: clean 95 % at {thr:6.2f} nm   " + "   ".join(row))
    had = np.array([E[i, onset[i], 0] > 0 for i in range(n)])
    print(f"  damaged scans with a followed object at the onset line: {had[(cls > 0)].mean():.2f}")
