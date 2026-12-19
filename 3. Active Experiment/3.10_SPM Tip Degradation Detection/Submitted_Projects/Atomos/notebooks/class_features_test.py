"""Classifier numbers test (damage type at line 1023) for damage_notes.md.
Usage: python notebooks/class_features_test.py scan_train_070 scan_train_101 ...
Simulates the detector's alarm at (true onset + 50) and uses only lines from there on,
compared with the scan's own lines 0-96. Prints one row per scan. NumPy only.
Numbers: rad (T1 bump radius z), hole (narrowest hole width z), lop (T5 lopsidedness z),
mis (trace/retrace mismatch z, signed), step (share of the radius rise reached in the
first 30 lines after the alarm), ghost (T4 copy-count score) and noff (number of strong
copy offsets)."""
import json, sys
import numpy as np
from pathlib import Path
C = Path('cache/rows')

def peaks_line(z, P):
    """Peaks with prominence >= P: returns list of (prom, width at 50%, wl30, wr30)."""
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < P: continue
        res = [prom]
        for f in (0.5, 0.3):
            lv = h - f * prom
            lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
            if not lb.size or not rb.size: res = None; break
            res += [k - lb[-1], rb[0] + 1]
        if res: out.append(res)   # prom, wl50, wr50, wl30, wr30
    return out

def robust_z(ys, v, lo=97):
    b = v[(ys < lo) & np.isfinite(v)]
    if b.size < 8: return np.full_like(v, np.nan)
    med = np.median(b); mad = 1.4826 * np.median(np.abs(b - med))
    return (v - med) / max(mad, 0.05 * abs(med) + 1e-3)

def maxf(a, k):
    p = np.pad(a, k, mode='edge')
    r = np.max(np.stack([p[k + i:k + i + a.shape[0], k:k + a.shape[1]] for i in range(-k, k + 1)]), 0)
    p = np.pad(r, k, mode='edge')
    return np.max(np.stack([p[k:k + a.shape[0], k + j:k + j + a.shape[1]] for j in range(-k, k + 1)]), 0)

def copy_hist(z, P, pix):
    zp = np.pad(z, 1, mode='edge')
    z = sum(zp[1 + i:1 + i + z.shape[0], 1 + j:1 + j + z.shape[1]] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
    loc = (z == maxf(z, 4)); prom = z + maxf(-z, 12)
    ys, xs = np.where(loc & (prom >= P))
    R = int(np.ceil(45 / pix)); H = np.zeros((2 * R + 1, 2 * R + 1))
    o = np.argsort(ys); ys, xs = ys[o], xs[o]
    for i in range(len(ys)):
        j = np.arange(i + 1, len(ys)); j = j[ys[j] - ys[i] <= R]
        dy = ys[j] - ys[i]; dx = xs[j] - xs[i]; d = np.hypot(dx, dy) * pix
        ok = (np.abs(dx) <= R) & (d >= 5) & (d <= 45)
        np.add.at(H, (dy[ok] + R, dx[ok] + R), 1); np.add.at(H, (-dy[ok] + R, -dx[ok] + R), 1)
    p = np.pad(H, 1)
    H = sum(p[1 + i:1 + i + H.shape[0], 1 + j:1 + j + H.shape[1]] for i in (-1, 0, 1) for j in (-1, 0, 1))
    return H / max(len(ys), 1), len(ys)

def features(sid):
    d = np.load(C / f'{sid}.npz'); t = d['trace'].astype(float); r = d['retrace'].astype(float)
    cls, on, pix = int(d['degradation_class']), int(d['onset_line']), float(d['pixel_size_nm'])
    zm = (t + r) / 2; zm = zm - np.median(zm, 1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(np.diff(zm[:97], axis=1))) / np.sqrt(2); P = max(5 * noise, 0.3)
    W = 8 if pix == 1 else 4
    lines = list(range(0, 97)) + list(range(100, 1024, 3))
    B = {y: peaks_line(zm[y], P) for y in lines}
    Hh = {y: peaks_line(-zm[y], P) for y in lines}
    allp = [p[0] for y in lines if y < 97 for p in B[y]]
    Pbig = max(3 * P, 0.3 * np.percentile(allp, 95)) if allp else 3 * P
    ys, rad, hole, lop = [], [], [], []
    for y in lines:
        if y < W: continue
        win = [yy for yy in lines if y - W < yy <= y]
        b = [p for yy in win for p in B[yy]]; h = [p for yy in win for p in Hh[yy]]
        strong = [p for p in b if p[0] >= Pbig]
        ys.append(y)
        rad.append(np.percentile([(p[1] + p[2]) ** 2 / (4 * p[0]) for p in b], 10) if len(b) >= 3 else np.nan)
        hole.append(np.percentile([p[1] + p[2] for p in h], 10) if len(h) >= 3 else np.nan)
        lop.append(np.sum([abs(p[3] - p[4]) / (p[3] + p[4]) * p[0] for p in strong]) / np.sum([p[0] for p in strong]) if len(strong) >= 2 else np.nan)
    ys = np.array(ys)
    zr, zh, zl = (robust_z(ys, np.array(v, float)) for v in (rad, hole, lop))
    df = t - r; mis = np.median(np.abs(df - np.median(df, 1, keepdims=True)), 1)
    zmis = robust_z(np.arange(1024), mis)
    a = min(on + 50, 1000)
    after = ys >= a
    med = lambda v, m: float(np.nanmedian(v[m])) if np.isfinite(v[m]).any() else np.nan
    f_rad, f_hole, f_lop = med(zr, after), med(zh, after), med(zl, after)
    f_mis = float(np.median(zmis[a:]))
    # step vs ramp: share of the final radius rise already reached in the first 30 lines after the alarm
    total = med(zr, ys >= max(a, 1024 - max(60, (1024 - a) // 3)))
    early = med(zr, (ys >= a) & (ys < a + 30))
    f_step = early / total if (np.isfinite(total) and total > 2 and np.isfinite(early)) else np.nan
    # copy count
    N = 200 if pix == 1 else 120
    y1 = min(a + N, 1024)
    H0, n0 = copy_hist(zm[:97], P, pix); H1, n1 = copy_hist(zm[a:y1], P, pix)
    if n1 < 10:
        g, noff = np.nan, 0
    else:
        ex = H1 - H0                       # extra partners per feature, at each offset
        g = float(ex.max())                # ~1 means nearly every feature gained a copy at one offset
        pk = (ex == maxf(ex, 2)) & (ex >= max(0.2, 0.5 * g))
        noff = int(pk.sum() // 2)          # mirror pairs counted once
    return cls, on, pix, f_rad, f_hole, f_lop, f_mis, f_step, g, noff, f'{n0}/{n1}'

if __name__ == '__main__':
    for sid in sys.argv[1:]:
        cls, on, pix, *f, n0 = features(sid)
        print(f"{sid},{cls},{pix:.0f},{on}," + ",".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in f) + f",{n0}", flush=True)
