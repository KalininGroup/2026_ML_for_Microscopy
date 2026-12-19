"""Candidate 1 probe: follow each object across lines and test its own edges for a persistent outward step.

Run from the repo root:
    F:/Anaconda/envs/microhack/python.exe results/track_a/c1_follow_probe.py          # build cache (if absent) + evaluate
    F:/Anaconda/envs/microhack/python.exe results/track_a/c1_follow_probe.py figure   # also draw c1_follow_cases.png

Per line: z = min(trace, retrace + line offset); objects = runs above three levels lo + f * relief (f = 0.15,
0.3, 0.5; lo = line 10th percentile, relief = running max of q99 - lo), each run with sub-pixel left/right edge
positions and the edge slope at the crossing. Runs are followed line to line by one-to-one column overlap (a
merge or split ends the track). For a track followed over W + k lines: a straight line is fitted to each edge's
positions over the W older lines and extrapolated over the k newest; d = smallest outward residual over the k
lines (so the step has to persist), z = d / rms of the fit residual (floor 0.25 px). A tip change shifts every
object edge outward by about R tan(theta / 2) at once and stays; an object that is soft from its first line gives
no step against itself. Per line and level: number of tracks tested, sum and max of clip(min(zL, zR)) (both
sides out), max of min(dL, dR) in nm, the same with max(zL, zR) (one side, double tip), and the log ratio of edge
slopes (fit window / test window, both sides softer). Lines where relief rose > 2 % inside the window are not
tested (level jump). Cached as ../HackathonNSF_ext/copilot_data/c1_follow_lines.npz.
Evaluation: per-line evidence -> p = running max from line 103, tau = median over 300 draws of the highest of 10
held-back clean scans (7 analytic + 3 sparse), `evaluate` from a2_info_weight_probe.py.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import json

import numba
import numpy as np

from copilot.features.build import DATA
from copilot.official import datasets

CACHE = DATA / "c1_follow_lines.npz"
FRACS = (0.15, 0.3, 0.5)
VARIANTS = ((12, 6), (12, 3))   # (W fit lines, k test lines)
H = 18                          # history length >= W + k
MAXRUN, ZC, S0 = 96, 6.0, 0.25
NOUT = 8                        # n, sum zmin, max zmin, max dmin_nm, sum zmax, max zmax, sum smin, max smin
SUBSETS = {"tune": range(0, 200), "tune_sparse": range(0, 200), "clean_calib": range(1500, 1650),
           "clean_sparse": range(750, 900)}


@numba.njit(cache=True)
def _fit_test(hx: np.ndarray, W: int, k: int, sign: float) -> tuple[float, float]:
    """hx: last W + k positions (oldest first). Returns (smallest outward residual over the k lines, fit rms)."""
    sx = sy = sxx = sxy = 0.0
    for t in range(W):
        sx += t
        sy += hx[t]
        sxx += t * t
        sxy += t * hx[t]
    den = W * sxx - sx * sx
    sl = (W * sxy - sx * sy) / den
    ic = (sy - sl * sx) / W
    rss = 0.0
    for t in range(W):
        r = hx[t] - (ic + sl * t)
        rss += r * r
    rms = np.sqrt(rss / (W - 2))
    dmin = 1e9
    for t in range(W, W + k):
        d = sign * (hx[t] - (ic + sl * t))
        dmin = min(dmin, d)
    return dmin, rms


@numba.njit(cache=True)
def follow_scan(z: np.ndarray, level: np.ndarray, ok: np.ndarray, px: float) -> np.ndarray:
    """(n_lines, n_variants, NOUT) evidence of a persistent outward edge step of followed objects, one level."""
    ny, nx = z.shape
    nv = len(VARIANTS)
    out = np.zeros((ny, nv, NOUT))
    ha, hb = np.full((MAXRUN, H), np.nan), np.full((MAXRUN, H), np.nan)
    hsa, hsb = np.zeros((MAXRUN, H)), np.zeros((MAXRUN, H))
    pa, pb = np.zeros((MAXRUN, H)), np.zeros((MAXRUN, H))
    psa, psb = np.zeros((MAXRUN, H)), np.zeros((MAXRUN, H))
    a, b, sa, sb = np.zeros(MAXRUN), np.zeros(MAXRUN), np.zeros(MAXRUN), np.zeros(MAXRUN)
    page = np.zeros(MAXRUN, np.int64)
    age = np.zeros(MAXRUN, np.int64)
    hits = np.zeros(MAXRUN, np.int64)
    pn = 0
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
                    if i > 0:
                        a[n] = i - (row[i] - lv) / (row[i] - row[i - 1])
                        sa[n] = (row[i] - row[i - 1]) / px
                    else:
                        a[n], sa[n] = np.nan, np.nan
                    if j + 1 < nx:
                        b[n] = j + (row[j] - lv) / (row[j] - row[j + 1])
                        sb[n] = (row[j] - row[j + 1]) / px
                    else:
                        b[n], sb[n] = np.nan, np.nan
                    n += 1
                i = j + 1
            else:
                i += 1
        hits[:pn] = 0
        for c in range(n):
            lo = a[c] if a[c] == a[c] else 0.0
            hi = b[c] if b[c] == b[c] else nx - 1.0
            match, count = -1, 0
            for p in range(pn):
                plo = pa[p, H - 1] if pa[p, H - 1] == pa[p, H - 1] else 0.0
                phi = pb[p, H - 1] if pb[p, H - 1] == pb[p, H - 1] else nx - 1.0
                if min(hi, phi) > max(lo, plo):
                    match = p
                    count += 1
                    hits[p] += 1
            age[c] = -(match + 1) if count == 1 else 0
        for c in range(n):
            p = -age[c] - 1
            if age[c] < 0 and hits[p] == 1:
                age[c] = page[p] + 1
                ha[c, :H - 1], hb[c, :H - 1] = pa[p, 1:], pb[p, 1:]
                hsa[c, :H - 1], hsb[c, :H - 1] = psa[p, 1:], psb[p, 1:]
            else:
                age[c] = 1
                ha[c, :H - 1], hb[c, :H - 1] = np.nan, np.nan
                hsa[c, :H - 1], hsb[c, :H - 1] = np.nan, np.nan
            ha[c, H - 1], hb[c, H - 1], hsa[c, H - 1], hsb[c, H - 1] = a[c], b[c], sa[c], sb[c]
        if ok[y]:
            for v in range(nv):
                W, k = VARIANTS[v]
                L = W + k
                for c in range(n):
                    if age[c] < L:
                        continue
                    xa, xb = ha[c, H - L:], hb[c, H - L:]
                    if np.isnan(xa).any() or np.isnan(xb).any():
                        continue
                    dl, rl = _fit_test(xa, W, k, -1.0)
                    dr, rr = _fit_test(xb, W, k, 1.0)
                    zl, zr = dl / max(rl, S0), dr / max(rr, S0)
                    zmin, zmax = min(zl, zr), max(zl, zr)
                    out[y, v, 0] += 1
                    out[y, v, 1] += min(max(zmin, 0.0), ZC)
                    out[y, v, 2] = max(out[y, v, 2], zmin)
                    out[y, v, 3] = max(out[y, v, 3], min(dl, dr) * px)
                    out[y, v, 4] += min(max(zmax, 0.0), ZC)
                    out[y, v, 5] = max(out[y, v, 5], zmax)
                    s_fa = np.abs(hsa[c, H - L:H - k]).mean()
                    s_ta = np.abs(hsa[c, H - k:]).mean()
                    s_fb = np.abs(hsb[c, H - L:H - k]).mean()
                    s_tb = np.abs(hsb[c, H - k:]).mean()
                    smin = min(np.log((s_fa + 1e-6) / (s_ta + 1e-6)), np.log((s_fb + 1e-6) / (s_tb + 1e-6)))
                    out[y, v, 6] += min(max(smin, 0.0), 2.0)
                    out[y, v, 7] = max(out[y, v, 7], smin)
        pn = n
        pa[:n], pb[:n], psa[:n], psb[:n], page[:n] = ha[:n], hb[:n], hsa[:n], hsb[:n], age[:n]
    return out


def measure(t: np.ndarray, r: np.ndarray, px: float) -> np.ndarray:
    """(n_lines, n_levels, n_variants, NOUT) float32 for one scan."""
    t, r = t.astype(np.float64), r.astype(np.float64)
    z = np.minimum(t, r + np.median(t - r, axis=1, keepdims=True))
    lo = np.quantile(z, 0.1, axis=1)
    relief = np.maximum.accumulate(np.quantile(z, 0.99, axis=1) - lo)
    L = max(w + k for w, k in VARIANTS)
    back = np.r_[np.full(L, relief[0]), relief][:len(relief)]
    ok = relief - back <= 0.02 * relief
    return np.stack([follow_scan(z, lo + f * relief, ok, px) for f in FRACS], axis=1).astype(np.float32)


def job_list(arg: tuple[str, int]) -> np.ndarray:
    lab = datasets.label(*arg)
    scan = datasets.generate(lab)
    return measure(scan["height_trace"], scan["height_retrace"], float(lab["pixel_size_nm"]))


def job_val(entry: dict) -> np.ndarray:
    t, r, info = scoring.load_scan(entry)
    return measure(t, r, float(info["pixel_size_nm"]))


def build_cache() -> None:
    out, labs = {}, {}
    with ProcessPoolExecutor(3) as pool:
        for name, idx in SUBSETS.items():
            out[name] = np.stack(list(pool.map(job_list, [(name, i) for i in idx], chunksize=4)))
            labs[name] = [datasets.label(name, i) for i in idx]
            print(name, out[name].shape, flush=True)
        val = scoring.load_entries("val")
        out["val"] = np.stack(list(pool.map(job_val, val)))
        labs["val"] = [e["labels"] for e in val]
    np.savez(CACHE, **out, labels=json.dumps(labs), index=json.dumps({k: list(v) for k, v in SUBSETS.items()}))


if __name__ == "__main__":
    if not CACHE.exists():
        build_cache()
    print("cache ready:", CACHE)
