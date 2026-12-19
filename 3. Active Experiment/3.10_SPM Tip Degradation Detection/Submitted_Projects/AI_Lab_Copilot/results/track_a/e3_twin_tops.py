"""Does a classical "the image appears twice" check find double tips that the stored detector misses?

Run from the repo root:
  PYTHONPATH=. NUMBA_NUM_THREADS=1 F:/Anaconda/envs/microhack/python.exe results/track_a/e3_twin_tops.py dev    # choose
  PYTHONPATH=. NUMBA_NUM_THREADS=1 F:/Anaconda/envs/microhack/python.exe results/track_a/e3_twin_tops.py eval   # once
  ... e3_twin_tops.py check                                                                             # self-check
Measurements are cached in ../HackathonNSF_ext/copilot_data/e3/ (delete the folder to measure again).

Every line is combined from trace and retrace as in lines.py. All scores are causal.
Signal A, one vote per crossing for a signed lag in px (positive = to the right of the main feature):
  A1 tops       main top -> highest other separate top within 40 nm
  A2 shoulders  main top -> strongest other kink (top or shoulder) within 40 nm
  A3 edges      object edge -> a second edge of the same direction further out, flatter in between
  score(y) = max over lags of share(last 48 lines, lag +-1 px) - share(all lines before), share = votes / (crossings + N0)
Signal B, 2-D autocorrelation at lags of 5-40 nm, over the last 48 lines minus all lines before:
  B1 heights (high-passed over 41 px, positive part), B2 slope cut off at a low level, B3 kinks cut off at a low level
  peak = value minus the mean on a ring around the lag; smallest peak of three windows 16 lines apart, lag +-1 cell;
  score(y) = max over lags.
Scores are divided by a constant per pixel size (97.5 % point of the dev clean scans), then a running maximum is taken
from line 103. Fixed on dev before the evaluation: lags 5-40 nm, N0 = 30, primary variant B2 (most dev scans found,
2 of 60; no variant or N0 found more than 2). Alarm level: at most 2.5 % of the held-back clean scans of the same list lie above it.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numba
import numpy as np

from copilot.features.build import DATA
from copilot.official.datasets import generate, label

CACHE = DATA / "e3"
NAMES = ("A1", "A2", "A3", "B1", "B2", "B3")
WIN, FIRST, HOP, RMAX = 48, 103, 8, 40
N0 = 30.0  # crossings added to the denominator of a share (chosen on dev from 10, 30, 100)
TAU = 0.886  # level of the stored detector


@numba.njit(cache=True)
def _prepare(t, r, px, z, maps):
    """Combined, lightly smoothed line z; the three maps of signal B; returns sigma."""
    n = t.size
    d = t - r
    off = np.median(d)
    sigma = 1.4826 * np.median(np.abs(d - off)) / np.sqrt(2.0)
    for i in range(n):
        z[i] = min(t[i], r[i] + off)
    if px < 3:
        for _ in range(2):
            a = z[0]
            for i in range(1, n - 1):
                b = z[i]
                z[i] = 0.25 * a + 0.5 * b + 0.25 * z[i + 1]
                a = b
    h = 3 if px < 3 else 1
    cs = np.zeros(n + 1)
    for i in range(n):
        cs[i + 1] = cs[i] + z[i]
    ge, ce = max(5 * sigma, 0.3), max(5 * sigma, 0.25)
    maps[:] = 0
    for i in range(h, n - h):
        lo, hi = max(0, i - 20), min(n, i + 21)
        v = z[i] - (cs[hi] - cs[lo]) / (hi - lo)
        maps[0, i] = max(0.0, v)
        g = z[i + 1] - z[i - 1]
        maps[1, i] = 0.0 if abs(g) < 0.5 * ge else min(1.0, max(-1.0, g / ge))
        c = z[i] - 0.5 * (z[i - h] + z[i + h])
        maps[2, i] = 0.0 if c < 0.5 * ce else min(1.0, c / ce)
    return sigma


@numba.njit(cache=True)
def _votes(z, sigma, px, votes, count):
    """Add the votes of one line: votes[variant, RMAX + lag], count[variant, 0 / 1] (A3: falling / rising edges)."""
    n = z.size
    R, Lmin = int(round(40 / px)), max(1, int(round(5 / px)))
    h = 3 if px < 3 else 1
    top, small = max(5 * sigma, 0.25), max(3 * sigma, 0.15)
    ism = np.zeros(n, np.bool_)
    kink = np.zeros(n)
    g = np.zeros(n)
    for i in range(h, n - h):
        kink[i] = z[i] - 0.5 * (z[i - h] + z[i + h])
        g[i] = z[i + 1] - z[i - 1]
        ok = True
        for j in range(i - h, i + h + 1):
            if z[j] > z[i] or (z[j] == z[i] and j < i):
                ok = False
                break
        ism[i] = ok
    for i in range(R, n - R):
        if not ism[i]:
            continue
        main, lo_l, lo_r = True, z[i], z[i]
        for j in range(1, R + 1):
            if z[i - j] >= z[i] or z[i + j] > z[i]:
                main = False
                break
            lo_l, lo_r = min(lo_l, z[i - j]), min(lo_r, z[i + j])
        if not main or z[i] - max(lo_l, lo_r) < top:
            continue
        count[0, 0] += 1
        count[1, 0] += 1
        best, lag = -np.inf, 0
        bk, klag = small, 0
        for s in (-1, 1):
            dip = z[i]
            for j in range(1, R + 1):
                k = i + s * j
                dip = min(dip, z[k])
                if j < Lmin:
                    continue
                if ism[k] and z[k] - dip > small and z[k] > best:
                    best, lag = z[k], s * j
                if h < k < n - h - 1 and kink[k] > bk and kink[k] >= kink[k - 1] and kink[k] >= kink[k + 1]:
                    bk, klag = kink[k], s * j
        if lag:
            votes[0, RMAX + lag] += 1
        if klag:
            votes[1, RMAX + klag] += 1
    # A3: edges of the same direction, one after the other
    ge = max(5 * sigma, 0.3)
    for s in (-1, 1):  # -1 falling (outward = right), +1 rising (outward = left)
        last, low = -10 ** 6, np.inf
        for i in range(h, n - h):
            v = s * g[i]
            low = min(low, v)
            if v < ge:
                continue
            ok = True
            for j in range(max(0, i - h), min(n, i + h + 1)):
                w = s * g[j]
                if w > v or (w == v and j < i):
                    ok = False
                    break
            if not ok:
                continue
            count[2, 0 if s < 0 else 1] += 1
            d = i - last
            if Lmin <= d <= R and low < 0.5 * min(v, s * g[last]):
                votes[2, RMAX + (d if s < 0 else -d)] += 1
            last, low = i, v


@numba.njit(cache=True, fastmath=True)
def _corr(ring, y, step, nu, nv, num, den, energy):
    """Add line y to the correlation sums; lag = ((iu - nu) * step px along, iv * step lines back)."""
    rows, n = ring.shape
    cur = ring[y % rows]
    e = np.float32(0)
    for x in range(n):
        e += cur[x] * cur[x]
    energy[y % rows] = e
    for iv in range(nv + 1):
        v = iv * step
        if v > y:
            break
        prev = ring[(y - v) % rows]
        q = np.sqrt(e * energy[(y - v) % rows])
        for iu in range(2 * nu + 1):
            u = (iu - nu) * step
            s = np.float32(0)
            for x in range(max(0, u), min(n, n + u)):
                s += cur[x] * prev[x - u]
            num[iv, iu] += s
            den[iv, iu] += q


@numba.njit(cache=True)
def _peak(S, nu, nv, ring_r, inside, out):
    """out = S minus its mean on the square ring at distance ring_r cells; S(-u, -v) = S(u, v)."""
    for iv in range(nv + 1):
        for iu in range(2 * nu + 1):
            out[iv, iu] = -1.0
            if not inside[iv, iu]:
                continue
            a, c = 0.0, 0
            for b in range(-ring_r, ring_r + 1):
                for d in range(-ring_r, ring_r + 1):
                    if max(abs(b), abs(d)) != ring_r:
                        continue
                    vv, uu = iv + b, iu - nu + d
                    if vv < 0:
                        vv, uu = -vv, -uu
                    if vv > nv or abs(uu) > nu:
                        continue
                    a += S[vv, uu + nu]
                    c += 1
            out[iv, iu] = S[iv, iu] - a / c


def measure(trace: np.ndarray, retrace: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Votes (lines, 3, 2*RMAX+1), counts (lines, 3, 2), B scores (lines, 3), B lags (lines, 3, 2) in nm."""
    ny, n = trace.shape
    votes, count = np.zeros((ny, 3, 2 * RMAX + 1), np.uint8), np.zeros((ny, 3, 2), np.uint16)
    score, lags = np.zeros((ny, 3), np.float32), np.zeros((ny, 3, 2), np.float32)
    step, ring_r = (2, 3) if px < 3 else (1, 2)
    cell = step * px
    nu = int(round(40 / cell)) + ring_r
    nv = nu
    dist = cell * np.hypot(np.arange(nv + 1)[:, None], np.arange(-nu, nu + 1)[None])
    inside = (dist >= 5) & (dist <= 40)
    inside[0, :nu + 1] = False
    rows = nv * step + 1
    ring, energy = np.zeros((3, rows, n), np.float32), np.zeros((3, rows), np.float32)
    num, den = np.zeros((2, 3, nv + 1, 2 * nu + 1))
    past: list[tuple[np.ndarray, np.ndarray]] = [(num.copy(), den.copy())]  # sums after 0, HOP, 2 HOP ... lines
    peaks: list[np.ndarray] = []
    z, maps = np.zeros(n), np.zeros((3, n), np.float32)
    for y in range(ny):
        sigma = _prepare(trace[y].astype(np.float64), retrace[y].astype(np.float64), px, z, maps)
        _votes(z, sigma, px, votes[y], count[y])
        for k in range(3):
            ring[k, y % rows] = maps[k]
            _corr(ring[k], y, step, nu, nv, num[k], den[k], energy[k])
        if y:
            score[y], lags[y] = score[y - 1], lags[y - 1]
        if (y + 1) % HOP:
            continue
        past.append((num.copy(), den.copy()))
        P = np.full(num.shape, -1.0)
        if y + 1 >= 64:  # a full window and some lines before it
            nb, db = past[-1 - WIN // HOP]
            floor = 0.1 * WIN * den[:, :1, :] / (y + 1) + 1e-9  # few objects in a window: pulled towards zero
            S = (num - nb) / (den - db + floor) - nb / (db + floor)
            for k in range(3):
                _peak(S[k], nu, nv, ring_r, inside, P[k])
        wide = np.full((3, nv + 3, 2 * nu + 3), -1.0)
        wide[:, 1:-1, 1:-1] = P
        peaks.append(np.max([wide[:, 1 + b:nv + 2 + b, 1 + d:2 * nu + 2 + d] for b in (-1, 0, 1) for d in (-1, 0, 1)], axis=0))
        if len(peaks) >= 5:
            low = np.minimum(P, np.minimum(peaks[-3], peaks[-5]))
            for k in range(3):
                iv, iu = np.unravel_index(np.argmax(low[k]), low[k].shape)
                score[y, k], lags[y, k] = max(low[k, iv, iu], 0), ((iu - nu) * cell, iv * cell)
    return votes, count, score, lags


def a_scores(votes: np.ndarray, count: np.ndarray, px: float, n0: float) -> tuple[np.ndarray, np.ndarray]:
    """Signal A per line (lines, 3) and the lag in px behind it."""
    ny = votes.shape[0]
    v = votes.astype(np.float64)
    v[:, :, 1:-1] = v[:, :, 1:-1] + v[:, :, 2:] + v[:, :, :-2]
    c = np.repeat(count[:, :, :1].astype(np.float64), 2 * RMAX + 1, axis=2)
    c[:, 2, :RMAX] = count[:, 2, 1:2]  # negative lags: rising edges
    V, C = (np.concatenate([np.zeros((1, *a.shape[1:])), np.cumsum(a, 0)]) for a in (v, c))
    e = np.arange(1, ny + 1)
    b = np.maximum(e - WIN, 0)
    s = (V[e] - V[b]) / (C[e] - C[b] + n0) - V[b] / (C[b] + n0)
    j = np.argmax(s, axis=2)
    return np.maximum(np.take_along_axis(s, j[:, :, None], 2)[:, :, 0], 0), j - RMAX


def job(a: tuple[str, int]):
    """Measurements of one list entry."""
    lab = label(*a)
    s = generate(lab)
    return (lab, *measure(s["height_trace"], s["height_retrace"], lab["pixel_size_nm"]))


def get(tag: str, name: str, ids: list[int]) -> tuple[list[dict], list[np.ndarray]]:
    """Labels and measurements of the entries, from the cache or newly measured."""
    f = CACHE / f"{tag}.npz"
    if not f.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(3) as pool:
            done = list(pool.map(job, [(name, i) for i in ids], chunksize=4))
        np.savez_compressed(f, labels=json.dumps([d[0] for d in done]),
                            **{k: np.stack([d[j + 1] for d in done]) for j, k in enumerate(("votes", "count", "b", "lag"))})
        print(f"{tag}: {len(ids)} scans measured in {time.perf_counter() - t0:.0f} s, {f.stat().st_size / 1e6:.0f} MB", flush=True)
    with np.load(f) as a:
        lab = json.loads(str(a["labels"]))
        assert [x["scan_id"] for x in lab] == [f"{name}_{i:05d}" for i in ids]
        return lab, [a[k] for k in ("votes", "count", "b", "lag")]


def curves(data, n0: float = N0) -> tuple[np.ndarray, np.ndarray]:
    """Per-line scores (scans, lines, 6) and whether the lag behind each is the true one (+-1 px / cell, class 3 only)."""
    lab, (votes, count, b, lag) = data
    S, hit = np.zeros((len(lab), 1024, 6)), np.zeros((len(lab), 1024, 6), bool)
    for i, x in enumerate(lab):
        px = x["pixel_size_nm"]
        S[i, :, :3], j = a_scores(votes[i], count[i], px, n0)
        S[i, :, 3:] = b[i]
        if x["degradation_class"] == 3:
            du, dv = x["tip_params"]["offset_nm"][:2]
            tol = 1.01 * (2 if px < 3 else 1) * px
            hit[i, :, :3] = np.abs(j * px - du) <= 1.01 * px
            # on lines where the copy is the higher of the two, the original is the second top: sign reversed
            hit[i, :, :2] |= np.abs(j[:, :2] * px + du) <= 1.01 * px
            m = lag[i]
            hit[i, :, 3:] = ((np.abs(m[..., 0] - du) <= tol) & (np.abs(m[..., 1] - dv) <= tol)
                             | (np.abs(m[..., 0] + du) <= tol) & (np.abs(m[..., 1] + dv) <= tol))
    S[:, :FIRST] = 0
    return S, hit


def level(final: np.ndarray, rate: float = 0.025) -> float:
    """Alarm level (score > level) with at most `rate` of the clean scans above it."""
    return np.sort(final)[len(final) - 1 - int(rate * len(final))]


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) with ties counted half."""
    return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())


def table(title: str, dmg, clean, scale: np.ndarray, missed: np.ndarray, n0: float = N0) -> list[int]:
    """Print one row per variant; return how many missed scans each finds after the onset."""
    (Sd, ok), (Sc, _) = curves(dmg, n0), curves(clean, n0)
    f = lambda L: scale[(np.array([x["pixel_size_nm"] for x in L]) > 3).astype(int)][:, None]
    Rd, Rc = np.maximum.accumulate(Sd / f(dmg[0]), 1), np.maximum.accumulate(Sc / f(clean[0]), 1)
    on = np.array([x["onset_line"] for x in dmg[0]])
    print(f"\n{title}: {len(on)} double tips, {missed.sum()} missed by the stored detector, {len(Rc)} clean\n"
          "var  level clean>  found/missed  at true lag  found all  premature(all)  delay median  AUC all  AUC missed")
    found = []
    for k, name in enumerate(NAMES):
        lev = level(Rc[:, -1, k])
        al = Rd[:, :, k] > lev
        h = np.where(al[:, -1], al.argmax(1), -1)
        good = h >= on
        true = good & ok[np.arange(len(on)), np.maximum(h, 0), k]
        d = (h - on)[good & missed]
        found.append(int((good & missed).sum()))
        print(f"{name}  {lev:6.3f} {(Rc[:, -1, k] > lev).sum():4d}  {found[-1]:5d}/{missed.sum():3d}  {(true & missed).sum():10d}  "
              f"{good.sum():9d}  {((h >= 0) & (h < on)).sum():13d}  {np.median(d) if len(d) else np.nan:12.1f}  "
              f"{auc(Rd[:, -1, k], Rc[:, -1, k]):7.3f}  {auc(Rd[missed][:, -1, k], Rc[:, -1, k]):9.3f}")
    return found


def scales(clean, n0: float = N0) -> np.ndarray:
    """97.5 % point of the dev clean scans' final scores, per pixel size (1, 5 nm/px) and variant."""
    S = curves(clean, n0)[0].max(1)
    px = np.array([x["pixel_size_nm"] for x in clean[0]])
    return np.array([np.quantile(S[px == p], 0.975, axis=0) for p in (1.0, 5.0)])


def truth(name: str, dmg, missed: np.ndarray) -> None:
    """Upper bounds on the missed scans: object crossings after the onset, and visibility of the second apex."""
    from copilot.features.build import load
    _, vis, lab = load(name)
    vis = {x["scan_id"]: v for x, v in zip(lab, vis)}
    on = [x["onset_line"] for x in dmg[0]]
    count = dmg[1][1]
    n = np.array([[c[y:, 0, 0].sum(), c[y:, 2].sum()] for c, y in zip(count, on)])[missed]
    v = np.array([vis[x["scan_id"]] for x in dmg[0]])[missed]
    L = (v > 0.3).sum(1)
    print(f"{name}, {missed.sum()} missed: any top crossing after the onset {(n[:, 0] > 0).sum()}, any edge crossing "
          f"{(n[:, 1] > 0).sum()}, either {(n > 0).any(1).sum()}; second apex visible (vis > 0.3 nm) on any line {(L > 0).sum()}, "
          f"on >= 16 lines {(L >= 16).sum()}, on >= 48 lines {(L >= 48).sum()}; vis > 1 nm on any line {(v.max(1) > 1).sum()}")


def check() -> None:
    """Synthetic twin is found at the right lag; nothing depends on later lines."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:600, 0:1024]
    img = np.zeros((600, 1024))
    for _ in range(500):
        cy, cx, s, h = rng.uniform(0, 600), rng.uniform(0, 1024), rng.uniform(2, 4), rng.uniform(3, 10)
        img = np.maximum(img, h * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s)))
    twin = img.copy()
    twin[400:, 16:] = np.maximum(img[400:, 16:], img[396:596, :-16] - 1)
    t, r = (twin + rng.normal(0, 0.05, img.shape) for _ in range(2))
    v, c, b, lag = measure(t, r, 1.0)
    a, j = a_scores(v, c, 1.0, N0)
    for k in range(3):
        print(f"A{k + 1}: before {a[150:400, k].max():.3f} after {a[450:, k].max():.3f} lag {np.median(j[450:560, k]):.0f} (true 16)")
        print(f"B{k + 1}: before {b[150:400, k].max():.3f} after {b[450:, k].max():.3f} lag {np.median(lag[450:560, k], 0)} (true 16, 4)")
    assert a[450:, 0].max() > 1.5 * a[150:400, 0].max() and abs(abs(np.median(j[450:560, 0])) - 16) <= 1
    assert (b[450:].max(0) > 1.5 * b[150:400].max(0)).all() and (np.abs(np.median(lag[450:560], 0) - (16, 4)) <= 2).all()
    t2 = t.copy()
    t2[500:] = rng.normal(0, 30, t2[500:].shape)
    v2, c2, b2, _ = measure(t2, r, 1.0)
    assert np.array_equal(b2[:500], b[:500]) and np.array_equal(a_scores(v2, c2, 1.0, N0)[0][:500], a[:500]), "not causal"
    print("all checks passed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    t0 = time.perf_counter()
    if mode == "check":
        check()
        sys.exit()
    dev_c = get("dev_clean", "clean_sparse", list(range(300)))
    if mode == "dev":
        dev_d = get("dev_double", "train_sparse", list(range(3, 300, 5)))
        for n0 in (10.0, 30.0, 100.0):
            table(f"dev, N0 {n0:g}", dev_d, dev_c, scales(dev_c, n0), np.ones(60, bool), n0)
    else:
        sc = scales(dev_c)
        S = np.load(DATA / "n1" / "stored.npz")
        for name, cl, first in (("tune_sparse", "clean_sparse", 750), ("tune", "clean_calib", 1500)):
            ids = list(range(3, 600, 5))
            dmg, clean = get(name, name, ids), get(cl, cl, list(range(first, first + 300)))
            assert [str(S[f"{name}_ids"][i]) for i in ids] == [x["scan_id"] for x in dmg[0]]
            missed = S[f"{name}_p"][ids, -1] < TAU
            table(name, dmg, clean, sc, missed)
            truth(name, dmg, missed)
    print(f"{time.perf_counter() - t0:.0f} s")
