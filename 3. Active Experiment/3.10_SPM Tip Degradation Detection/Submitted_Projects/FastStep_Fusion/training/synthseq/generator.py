# -*- coding: utf-8 -*-
"""Generate 384-line synthetic training strips for the 3.10 row-sequence MLP.

Surfaces: official analytic kinds (60%) + own procedural look-alikes (40%):
rough textures, wavy filament/DNA networks, Gaussian blobs, terraced/flat islands,
mixtures.  Scans use the official simulator twin/tips; the clean baseline is the
first 100 rows of the strip (onset is always >= 120).  Labels use the strip's
first_observable_line (|ideal_degraded - ideal_healthy| > 0.3 nm).

Outputs under cache/:
  strips_train.npz  compact sampled rows (X, y, target, weight, scan_i, cls, onset, fol,
                    unobs, n_lines, pitch, proc)
  strips_hold.npz   full rows 103..383 for internal holdout strips (X, y, target, weight,
                    scan_i, cls, onset, fol, unobs, pitch, proc)
  strips_meta.jsonl per-strip metadata (idx, cls, onset, fol, pitch, source, style)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

HERE = Path(__file__).resolve().parent
# Extracted Challenge 3.10 participant package (not redistributed in this repository).
PKG = Path(os.environ.get("CHALLENGE_PKG", str(HERE.parents[1] / "participant_package"))).resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG / "code"))
import features as F  # noqa: E402
from simulator import surfaces, tips, twin  # noqa: E402

CACHE = Path(os.environ.get("CHALLENGE_CACHE", str(HERE / "cache")))
N_LINES = 384
MIN_ONSET = 103
OBS_THR = 0.3
KINDS = tuple(tips.CLASSES)  # clean gradual_blunting abrupt_fracture double_tip debris_pickup
CATS = tuple(surfaces.SURFACE_KINDS)
BASE_SEED = 20261218
LAG = 48
WIN = 256

W = dict(w_clean=1.5, w_near=1.7, w_mid=1.0, w_far=0.5, w_prenear=1.3, w_prefar=0.6,
         w_unobs=0.8, w_real=2.5, w_nonanalytic=1.6)
NEAR_AGE = 16
MID_AGE = 60


# --------------------------------------------------------------------------
# procedural look-alike surfaces (all heights in nm, coordinates in pixels)
# --------------------------------------------------------------------------
def _rough(n, nx, pitch, rng, rms=None):
    rms = rng.uniform(0.2, 1.6) if rms is None else rms
    s_nm = rng.uniform(1.5, 8.0)
    w = rng.standard_normal((n, nx))
    w = gaussian_filter(w, sigma=max(0.6, s_nm / pitch), mode="reflect")
    w -= w.mean()
    sd = w.std()
    if sd > 1e-9:
        w *= rms / sd
    return w


def _add_ridge(surf, x_px, y_px, h, sig_px, mode="max"):
    """Stamp a Gaussian ridge along a polyline (y_px(x_px)) with height h."""
    n, nx = surf.shape
    x_px = np.asarray(x_px)
    y_px = np.asarray(y_px)
    x0 = max(0, int(np.floor(x_px.min() - 3 * sig_px)))
    x1 = min(nx, int(np.ceil(x_px.max() + 3 * sig_px)) + 1)
    if x1 <= x0:
        return
    xs = np.arange(x0, x1)
    yy = np.interp(xs, x_px, y_px)
    rad = int(np.ceil(3 * sig_px))
    for k in range(rad * 2 + 1):
        dy = (k - rad)
        rows = np.round(yy + dy).astype(int)
        ok = (rows >= 0) & (rows < n)
        if not ok.any():
            continue
        val = h * np.exp(-0.5 * (dy / sig_px) ** 2)
        r = rows[ok]
        c = xs[ok]
        if mode == "max":
            np.maximum.at(surf, (r, c), val)
        else:
            surf[r, c] += val


def _style_filaments(surf, pitch, rng, add_blobs=True):
    n, nx = surf.shape
    W_nm = nx * pitch
    H_nm = n * pitch
    K = int(rng.integers(4, 15))
    for _ in range(K):
        n_ctrl = int(rng.integers(3, 8))
        xc = np.linspace(-0.1 * W_nm, 1.1 * W_nm, n_ctrl)
        yc = rng.uniform(-0.05 * H_nm, 1.05 * H_nm, n_ctrl)
        # random smooth perturbation
        xs = np.arange(nx) * pitch
        yk = np.interp(xs, xc, yc)
        amp = rng.uniform(2.0, 35.0)
        per = rng.uniform(80.0, 400.0)
        ph = rng.uniform(0, 2 * np.pi)
        yk = yk + amp * np.sin(2 * np.pi * xs / per + ph)
        h = rng.uniform(1.5, 12.0)
        sig_px = max(0.65, rng.uniform(1.2, 3.8) / pitch)
        _add_ridge(surf, xs / pitch, yk / pitch, h, sig_px, "max")
    # DNA-like loops
    n_loop = int(rng.integers(0, 3))
    for _ in range(n_loop):
        cx, cy = rng.uniform(0, W_nm), rng.uniform(0, H_nm)
        rx, ry = rng.uniform(25, 120), rng.uniform(20, 80)
        ang = rng.uniform(0, np.pi)
        t = np.linspace(0, 2 * np.pi, 90)
        ex = rx * np.cos(t)
        ey = ry * np.sin(t)
        x = cx + ex * np.cos(ang) - ey * np.sin(ang)
        y = cy + ex * np.sin(ang) + ey * np.cos(ang)
        order = np.argsort(x)
        # split into two branches of the ellipse by x -> draw upper and lower arcs
        for sgn in (-1, 1):
            xs = np.arange(0, nx)
            rel = (xs * pitch - cx) / max(rx, 1.0)
            ok = np.abs(rel) <= 1.0
            if ok.sum() < 3:
                continue
            yy = cy + sgn * ry * np.sqrt(np.maximum(1 - rel[ok] ** 2, 0))
            # rotate back
            xr = (xs[ok] * pitch - cx) * np.cos(ang) + (yy - cy) * np.sin(ang) + cx
            yr = -(xs[ok] * pitch - cx) * np.sin(ang) + (yy - cy) * np.cos(ang) + cy
            o = np.argsort(xr)
            _add_ridge(surf, xr[o] / pitch, yr[o] / pitch, rng.uniform(1.5, 8.0),
                       max(0.65, rng.uniform(1.2, 3.5) / pitch), "max")
    if add_blobs:
        Kb = int(rng.integers(0, 12))
        for _ in range(Kb):
            cx, cy = rng.uniform(0, nx), rng.uniform(0, n)
            sx = max(0.8, rng.uniform(2.0, 10.0) / pitch) * rng.uniform(0.7, 1.5)
            sy = sx * rng.uniform(0.6, 1.6)
            h = rng.uniform(1.0, 8.0)
            _add_blob(surf, cx, cy, sx, sy, h, "max")


def _add_blob(surf, cx, cy, sx, sy, h, mode="add"):
    n, nx = surf.shape
    x0 = max(0, int(cx - 3 * sx)); x1 = min(nx, int(cx + 3 * sx) + 1)
    y0 = max(0, int(cy - 3 * sy)); y1 = min(n, int(cy + 3 * sy) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1)[None, :]
    ys = np.arange(y0, y1)[:, None]
    g = h * np.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
    if mode == "max":
        np.maximum(surf[y0:y1, x0:x1], g, out=surf[y0:y1, x0:x1])
    else:
        surf[y0:y1, x0:x1] += g


def _style_blobs(surf, pitch, rng):
    n, nx = surf.shape
    K = int(rng.integers(6, 45))
    for _ in range(K):
        cx, cy = rng.uniform(0, nx), rng.uniform(0, n)
        sig_nm = rng.uniform(2.5, 45.0)
        sx = max(0.8, sig_nm / pitch)
        sy = sx * rng.uniform(0.6, 1.6)
        h = rng.uniform(2.0, 32.0) * (0.4 + 0.6 * min(1.0, sig_nm / 20.0))
        _add_blob(surf, cx, cy, sx, sy, h, "max")


def _style_terraces(surf, pitch, rng):
    n, nx = surf.shape
    W_nm, H_nm = nx * pitch, n * pitch
    mode = int(rng.integers(3))
    if mode == 0:
        # irregular Voronoi-like terraces from thresholded smooth random fields
        f = gaussian_filter(rng.standard_normal((n, nx)), sigma=rng.uniform(12, 45) / pitch, mode="reflect")
        f += 0.6 * gaussian_filter(rng.standard_normal((n, nx)), sigma=rng.uniform(4, 15) / pitch, mode="reflect")
        qs = np.quantile(f, rng.uniform(0.3, 0.7))
        lvl = rng.uniform(3.0, 18.0) * (f > qs)
        surf += lvl
    elif mode == 1:
        # flat-topped rounded islands (SimuScan-like)
        K = int(rng.integers(2, 9))
        for _ in range(K):
            cx, cy = rng.uniform(0, W_nm), rng.uniform(0, H_nm)
            a, b = rng.uniform(30, 160), rng.uniform(25, 120)
            ang = rng.uniform(0, np.pi)
            h = rng.uniform(4.0, 35.0)
            edge = rng.uniform(2.0, 12.0)
            xs = np.arange(nx)[None, :] * pitch - cx
            ys = np.arange(n)[:, None] * pitch - cy
            u = xs * np.cos(ang) + ys * np.sin(ang)
            v = -xs * np.sin(ang) + ys * np.cos(ang)
            r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
            step = 1.0 / (1.0 + np.exp(np.clip((r - 1.0) * min(a, b) / edge, -30, 30)))
            np.maximum(surf, h * step, out=surf)
    else:
        # slanted step edges
        xs = np.arange(nx)[None, :] * pitch
        ys = np.arange(n)[:, None] * pitch
        n_steps = int(rng.integers(1, 4))
        for _ in range(n_steps):
            th = rng.uniform(0, np.pi)
            c = rng.uniform(-0.2, 1.2) * (W_nm * abs(np.cos(th)) + H_nm * abs(np.sin(th)))
            step = rng.uniform(-15.0, 15.0)
            edge = rng.uniform(2.0, 15.0)
            d = (xs - W_nm * 0.5) * np.cos(th) + (ys - H_nm * 0.5) * np.sin(th) - c
            surf += step * (1.0 / (1.0 + np.exp(np.clip(-d / edge, -30, 30))))
    surf += _rough(n, nx, pitch, rng, rms=rng.uniform(0.15, 0.9))


def proc_surface(style, rng, n=N_LINES, nx=1024, pitch=1.0):
    surf = np.zeros((n, nx), dtype=np.float64)
    if style == "rough":
        surf = _rough(n, nx, pitch, rng, rms=rng.uniform(0.4, 2.5))
        # a few soft bumps / pits
        for _ in range(int(rng.integers(0, 6))):
            _add_blob(surf, rng.uniform(0, nx), rng.uniform(0, n),
                      max(0.9, rng.uniform(4, 30) / pitch), max(0.9, rng.uniform(4, 30) / pitch),
                      rng.uniform(-8, 8), "add")
    elif style == "filaments":
        surf = _rough(n, nx, pitch, rng, rms=rng.uniform(0.15, 1.0))
        _style_filaments(surf, pitch, rng, add_blobs=True)
    elif style == "blobs":
        surf = _rough(n, nx, pitch, rng, rms=rng.uniform(0.1, 0.8))
        _style_blobs(surf, pitch, rng)
    elif style == "terraces":
        surf = np.zeros((n, nx), dtype=np.float64)
        _style_terraces(surf, pitch, rng)
    else:  # mixture
        sub = int(rng.integers(4))
        surf = _rough(n, nx, pitch, rng, rms=rng.uniform(0.15, 0.9))
        if sub == 0:
            _style_filaments(surf, pitch, rng, add_blobs=True)
            _style_blobs(surf, pitch, rng) if rng.random() < 0.5 else None
        elif sub == 1:
            _style_blobs(surf, pitch, rng)
            if rng.random() < 0.5:
                _style_filaments(surf, pitch, rng, add_blobs=False)
        elif sub == 2:
            _style_terraces(surf, pitch, rng)
            if rng.random() < 0.5:
                _style_blobs(surf, pitch, rng)
        else:
            _style_filaments(surf, pitch, rng, add_blobs=True)
            _style_terraces(surf, pitch, rng) if rng.random() < 0.35 else None
            # scale heights down sometimes
            surf = surf * rng.uniform(0.4, 1.2)
    return surf.astype(np.float32)


PROC_STYLES = ["rough", "filaments", "blobs", "terraces", "mixtures"]
PROC_P = np.array([0.14, 0.30, 0.20, 0.10, 0.26])


def draw_strip_meta(idx, base_seed=BASE_SEED, holdout=False):
    rng = np.random.Generator(np.random.PCG64([base_seed, int(idx)]))
    cls = int(idx % 5)
    kind = KINDS[cls]
    pitch = float([1.0, 5.0][int(rng.integers(2))])
    if cls == 0:
        proc = int(rng.random() < 0.50)
    else:
        proc = int(rng.random() < 0.36)
    if proc:
        src = "proc"
        cat = PROC_STYLES[int(rng.choice(len(PROC_STYLES), p=PROC_P))]
    else:
        src = "analytic"
        cat = CATS[int(rng.integers(len(CATS)))]
    onset = int(rng.integers(120, 245))  # [120, 244]
    seed = int(rng.integers(0, 2 ** 62))
    tip_seed = int(rng.integers(0, 2 ** 62))
    surf_seed = int(rng.integers(0, 2 ** 62))
    conf_seed = int(rng.integers(0, 2 ** 62))
    return dict(idx=int(idx), cls=cls, kind=kind, pitch=pitch, proc=proc, src=src, cat=cat,
                onset=int(onset), seed=seed, tip_seed=tip_seed, surf_seed=surf_seed,
                conf_seed=conf_seed, holdout=bool(holdout))


def build_strip(meta, floors):
    """Simulate one strip and return scan arrays + labels + features."""
    n = N_LINES
    pitch = float(meta["pitch"])
    kind = meta["kind"]
    cls = int(meta["cls"])
    base = tips.TipState()
    # draw tip params for a 1024-line scan so blunting ramp / offsets follow the real ranges
    if cls == 0:
        schedule = tips.hold_tip_state(base, n)
        tip_params = {}
    else:
        _, smeta = tips.sample_tip_schedule(kind, seed=meta["tip_seed"], pixel_size_nm=pitch,
                                            n_lines=1024, base=base)
        tip_params = smeta["tip_params"]
        schedule = tips.tip_schedule(kind, meta["onset"], n_lines=n, base=base, **tip_params)
    if meta["proc"]:
        rng = np.random.Generator(np.random.PCG64([int(meta["surf_seed"]), 3]))
        band = proc_surface(meta["cat"], rng, n=n, nx=1024, pitch=pitch)
    else:
        S = surfaces.generate_surface(meta["cat"], seed=int(meta["surf_seed"]), pixel_size_nm=pitch)
        ybar = int(meta["surf_seed"] % (1024 - n + 1))
        band = S[ybar:ybar + n].copy()
    conf = twin.sample_confounders(int(meta["conf_seed"]))
    rate = twin.sample_line_rate_hz(int(meta["seed"]), pitch)
    scan = twin.simulate_scan(band, schedule, pitch, seed=int(meta["seed"]), confounders=conf,
                              line_rate_hz=rate)
    tr = scan["height_trace"].astype(np.float64)
    rt = scan["height_retrace"].astype(np.float64)
    # observable line: first row where |ideal_degraded - ideal_healthy| > 0.3 nm
    if cls == 0:
        fol = -1
    else:
        healthy = twin.dilate_rows(band, tips.hold_tip_state(base, n), pitch,
                                   scan_angle_deg=0).astype(np.float64) + base.z_offset_nm
        D = np.max(np.abs(scan["ideal"].astype(np.float64) - healthy), axis=1)
        hits = np.flatnonzero(D > OBS_THR)
        fol = int(hits[0]) if hits.size else -1
    X = F.scan_features(tr, rt, pitch, floors)
    onset = int(meta["onset"])
    return X, onset, fol, tip_params


def row_weights(y, cls, onset, fol, unobs):
    y = np.asarray(y, np.int64)
    w = np.empty(len(y), np.float32)
    if cls == 0:
        w[:] = W["w_clean"]
        return w
    if unobs:
        w[:] = W["w_unobs"]
        return w
    ton = fol if fol >= 0 else onset
    age = y - ton
    w[:] = W["w_prefar"]
    w[(age >= -NEAR_AGE) & (age < 0)] = W["w_prenear"]
    w[(age >= 0) & (age < NEAR_AGE)] = W["w_near"]
    w[(age >= NEAR_AGE) & (age <= MID_AGE)] = W["w_mid"]
    w[age > MID_AGE] = W["w_far"]
    return w


def sample_rows(rng, cls, onset, fol, n, unobs, n_pre=30, n_post=30, tail=4, n_clean=100):
    if cls == 0 or unobs and cls == 0:
        rows = set(rng.choice(np.arange(MIN_ONSET, n - tail), size=min(n_clean, n - tail - MIN_ONSET), replace=False).tolist())
        rows.update(range(n - tail, n))
        return np.array(sorted(rows), np.int64)
    ton = fol if fol >= 0 else onset
    rows = set(range(max(MIN_ONSET, ton - NEAR_AGE), min(n, ton + NEAR_AGE)))
    mid = np.arange(ton + NEAR_AGE, min(n, ton + MID_AGE))
    rows.update(mid[::2].tolist())
    pre_pool = np.arange(MIN_ONSET, max(MIN_ONSET, ton - NEAR_AGE))
    if pre_pool.size:
        k = min(n_pre, pre_pool.size)
        rows.update(rng.choice(pre_pool, size=k, replace=False).tolist())
    post_pool = np.arange(ton + MID_AGE, n - tail)
    if post_pool.size:
        k = min(n_post, post_pool.size)
        rows.update(rng.choice(post_pool, size=k, replace=False).tolist())
    rows.update(range(n - tail, n))
    return np.array(sorted(rows), np.int64)


def work(job):
    meta, floors, holdout = job
    try:
        tt0 = time.time()
        X, onset, fol, tip_params = build_strip(meta, floors)
        dt_job = time.time() - tt0
        n = X.shape[0]
        cls = int(meta["cls"])
        unobs = bool(cls > 0 and fol < 0)
        rng = np.random.Generator(np.random.PCG64([BASE_SEED + 7, int(meta["idx"])]))
        if holdout:
            ys = np.arange(MIN_ONSET, n, dtype=np.int64)
        else:
            ys = sample_rows(rng, cls, onset, fol, n, unobs)
            if unobs:
                # uniform clean-like weights across sampled rows
                pass
        Xs = X[ys]
        target = np.where((cls > 0) & (not unobs) & (ys >= (fol if fol >= 0 else onset)),
                          cls, 0).astype(np.int8)
        w = row_weights(ys, cls, onset, fol, unobs)
        nrow = len(ys)
        res = dict(X=Xs.astype(np.float32), y=ys.astype(np.int16), target=target, weight=w,
                   scan_i=np.full(nrow, int(meta["idx"]), np.int32),
                   cls=np.full(nrow, cls, np.int8), onset=np.full(nrow, onset, np.int16),
                   fol=np.full(nrow, fol, np.int16), unobs=np.full(nrow, unobs, bool),
                   n_lines=np.full(nrow, n, np.int16), pitch=np.full(nrow, meta["pitch"], np.float32),
                   proc=np.full(nrow, meta["proc"], np.int8))
        m2 = {**meta, "onset": onset, "fol": fol, "unobs": unobs, "tip_params": str(tip_params),
              "n_rows": int(len(ys)), "dt": round(dt_job, 2)}
        return res, m2, None
    except Exception as e:  # noqa: BLE001
        return None, meta, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--hold", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    floors = np.load(CACHE / "floors.npz")["floors"]
    jobs = []
    for i in range(args.start, args.start + args.train):
        jobs.append((draw_strip_meta(i, args.base_seed, False), floors, False))
    for i in range(args.hold):
        jobs.append((draw_strip_meta(5000 + i, args.base_seed + 1, True), floors, True))
    print(f"jobs: {len(jobs)} strips (train {args.train} from {args.start}, hold {args.hold}), "
          f"floors={np.round(floors,4)[:5]}...", flush=True)
    t0 = time.time()
    tr_keys = ["X", "y", "target", "weight", "scan_i", "cls", "onset", "fol", "unobs", "n_lines", "pitch", "proc"]
    tr_lists = {k: [] for k in tr_keys}
    ho_keys = tr_keys
    ho_lists = {k: [] for k in ho_keys}
    metas = []
    errs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (res, m2, err) in enumerate(ex.map(work, jobs, chunksize=4), 1):
            if res is None:
                errs += 1
                print("ERR", m2.get("idx"), err, flush=True)
            else:
                metas.append(m2)
                if m2["holdout"]:
                    for kk in ho_keys:
                        ho_lists[kk].append(res[kk])
                else:
                    for kk in tr_keys:
                        tr_lists[kk].append(res[kk])
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} elapsed {el:.0f}s eta {el/k*(len(jobs)-k):.0f}s errs {errs}", flush=True)
    def cat(d):
        out = {}
        for k, v in d.items():
            out[k] = np.concatenate(v) if len(v) else np.zeros(0, np.float32)
        return out
    tr = cat(tr_lists)
    ho = cat(ho_lists)
    tag = args.tag
    np.savez_compressed(CACHE / f"strips_train{tag}.npz", **tr)
    np.savez_compressed(CACHE / f"strips_hold{tag}.npz", **ho)
    with open(CACHE / f"strips_meta{tag}.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    print("train rows", tr["X"].shape, "hold rows", ho["X"].shape, "metas", len(metas), "errs", errs,
          "total %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
