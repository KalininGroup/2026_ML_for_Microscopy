"""Measured position references: timed reference-strip re-scans registered against a stored template.

v2 scored references as true displacement + Gaussian noise. Here a reference is an actual measurement:
the scanner leaves the frame, re-scans 8 lines (8 s, during which heating and drift continue), and the
strip is registered against a noisy template map of the surface recorded before heating. The estimate
then re-anchors the heater-history forecast (full reset or noise-weighted). Every frame is scored on the
same line-midpoint metric as the main study.

Two checks decide BEFORE spending scan time whether a strip can serve as a reference:
  precision  Cramer-Rao bound of a 2-D translation from the template's gradients (Robinson & Milanfar
             2004): sd = sigma * sqrt(diag(J^-1)), J = sum of grad grad^T. Accept if the worse axis is
             below the 3 nm reference precision assumed by the whole study.
  uniqueness the strip must not match a shifted copy of itself (2-6 px away, inside the matcher's reach)
             almost as well as its own position: local_margin > MARGIN_MIN. The threshold is set once,
             on the nominal instrument's calibration run A (calibrate_guard), never on test runs.
  lock range the nearest repeat (repeat_distance, up to +-64 px) is reported: on a periodic grating a
             match is precise but cannot tell neighbouring repeats apart, so if the forecast could be
             off by half a period the position stays 'unverified'.
A region that fails either check is never used; the forecast carries on and frames are flagged
'position unverified'. Strip choice: maximise the smaller eigenvalue of J (Shi & Tomasi 1994).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from . import correct as C
from .scan import Raster, Sample, reference

STRIP_ROWS = 8
SEARCH_PX = 3.0
NOISE_NM = 0.15
CRLB_MAX_NM = 3.0
MARGIN_MIN = 7.05   # set once by calibrate_guard() on the nominal instrument's calibration run A (outputs/strip_guard.json)
WIDE_PX = 64


def _rc(a):
    return a - a.mean(axis=-1, keepdims=True)


def template(sample: Sample, ras: Raster, seed=11):
    """Noisy pre-heating map of the stable surface (what the user recorded before the experiment)."""
    rng = np.random.default_rng(seed)
    return reference(sample, ras) + rng.normal(0, NOISE_NM, (ras.pixels, ras.pixels))


def strip_info(T, r0, px_nm, margin=8):
    """Precision (CRLB, nm per axis) and structure-tensor eigenvalues of rows r0..r0+7 (row-centred)."""
    S = _rc(T[r0:r0 + STRIP_ROWS])
    gy, gx = np.gradient(_rc(T)[max(r0 - 1, 0):r0 + STRIP_ROWS + 1], axis=(0, 1))
    off = 1 if r0 > 0 else 0
    gy = gy[off:off + STRIP_ROWS, margin:-margin]; gx = gx[off:off + STRIP_ROWS, margin:-margin]
    J = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
    lam = np.linalg.eigvalsh(J)
    sig2 = 2 * NOISE_NM ** 2                      # template and strip both noisy
    try:
        cov = sig2 * np.linalg.inv(J)
        crlb = np.sqrt(np.clip(np.diag(cov), 0, None)) * px_nm
    except np.linalg.LinAlgError:
        crlb = np.array([np.inf, np.inf])
    return dict(r0=int(r0), lam_min=float(lam[0]), crlb_x_nm=float(crlb[0]), crlb_y_nm=float(crlb[1]),
                crlb_nm=float(crlb.max()), S=S)


def _shift_ssd(T, r0, sy, sx, hi, m=8):
    n = T.shape[0]
    S = _rc(T[r0:r0 + STRIP_ROWS, m + hi:n - m - hi])
    rows = _rc(T[r0 + sy:r0 + sy + STRIP_ROWS])
    return np.sum((S - _rc(rows[:, m + hi + sx:n - m - hi + sx])) ** 2), S.size


def local_margin(T, r0, lo=2, hi=6):
    """Uniqueness inside the matcher's reach: min over integer shifts lo <= |s|_inf <= hi px of the
    template-vs-shifted-template SSD, in units of the expected noise SSD. A strip without detail in one
    direction scores about 1 (a shift along that direction costs nothing)."""
    n = T.shape[0]; best = np.inf
    for sy in range(-hi, hi + 1):
        if r0 + sy < 0 or r0 + sy + STRIP_ROWS > n:
            continue
        for sx in range(-hi, hi + 1):
            if max(abs(sx), abs(sy)) < lo:
                continue
            v, nn = _shift_ssd(T, r0, sy, sx, hi)
            best = min(best, v / (nn * 2 * NOISE_NM ** 2))
    return float(best)


def repeat_distance(T, r0, px_nm, threshold, wide=WIDE_PX, m=8, top=12):
    """Lock range (nm): distance to the nearest other position (up to +-64 px) that matches the strip about
    as well as its own (refined sub-pixel margin < threshold). On a periodic grating this is one period:
    if the forecast can be wrong by more than half of it, a successful match cannot prove the probe is back
    on the same feature rather than a neighbouring repeat. inf = no such position within reach."""
    n = T.shape[0]
    hi = wide
    S = _rc(T[r0:r0 + STRIP_ROWS, m + hi:n - m - hi]); noise = S.size * 2 * NOISE_NM ** 2
    sys_ = [sy for sy in range(-wide, wide + 1) if 0 <= r0 + sy and r0 + sy + STRIP_ROWS <= n]
    M = np.full((2 * wide + 1, 2 * wide + 1), np.inf)
    for sy in sys_:
        rows = _rc(T[r0 + sy:r0 + sy + STRIP_ROWS])
        for sx in range(-wide, wide + 1):
            M[sy + wide, sx + wide] = np.sum((S - _rc(rows[:, m + hi + sx:n - m - hi + sx])) ** 2)
    cand = []
    for iy in range(1, 2 * wide):
        for ix in range(1, 2 * wide):
            v = M[iy, ix]
            if np.isfinite(v) and v <= M[iy - 1:iy + 2, ix - 1:ix + 2].min() and np.hypot(iy - wide, ix - wide) >= 7:
                cand.append((v, iy - wide, ix - wide))
    cand.sort()
    cols = np.arange(m + hi, n - m - hi)
    best = np.inf
    for v, sy, sx in cand[:top]:
        g = np.arange(-1.0, 1.01, 0.25); bv = np.inf
        for dy in g:
            rr = (r0 + sy + dy + np.arange(STRIP_ROWS))[:, None] * np.ones((1, len(cols)))
            for dx in g:
                cc = (cols + sx + dx)[None, :] * np.ones((STRIP_ROWS, 1))
                bv = min(bv, np.sum((S - _rc(map_coordinates(T, [rr, cc], order=3, mode="nearest"))) ** 2))
        if bv / noise < threshold:
            best = min(best, np.hypot(sx, sy))
    return float(best * px_nm)


def choose(T, px_nm, rng, mode="selected", margin_min=None):
    """Pick a strip start row. selected: max lam_min among strips passing both checks; random: one seeded
    draw (no checks); weak: min lam_min (adversarial control); guarded_random: random draws until one
    passes both checks (at most 20; None if none does)."""
    n = T.shape[0]
    starts = np.arange(WIDE_PX // 8, n - STRIP_ROWS - WIDE_PX // 8)
    infos = {int(r): strip_info(T, r, px_nm) for r in starts}
    mm = MARGIN_MIN if margin_min is None else margin_min

    def passes(d):
        if "margin" not in d:
            d["margin"] = local_margin(T, d["r0"])
        return d["crlb_nm"] <= CRLB_MAX_NM and d["margin"] > mm
    if mode == "random":
        d = infos[int(rng.choice(starts))]; passes(d); return d
    if mode == "weak":
        d = min(infos.values(), key=lambda d: d["lam_min"]); passes(d); return d
    if mode == "selected":
        order = sorted(infos.values(), key=lambda d: -d["lam_min"])
        for d in order[:40]:
            if passes(d):
                return d
        return None
    if mode == "guarded_random":
        for r in rng.choice(starts, 20, replace=False):
            d = infos[int(r)]
            if passes(d):
                return d
        return None
    raise ValueError(mode)


def acquire(sample, ras, run, r0, k0, cmd, seed):
    """Measure strip rows r0..r0+7 starting at line k0 with lateral command cmd (2, 8) per line."""
    rng = np.random.default_rng(seed)
    x, y = ras.coords(); n = ras.pixels
    out = np.empty((STRIP_ROWS, n))
    for i in range(STRIP_ROWS):
        k = k0 + i
        tt = run.t[k] + (np.arange(n) + 0.5) / n * 0.5 * ras.line_time_s
        e = np.stack([np.interp(tt, run.t, run.d[a]) for a in range(3)])
        g = np.interp(tt, run.t, run.gain)
        X = g * x - (e[0] - cmd[0, i]); Y = g * y[r0 + i] - (e[1] - cmd[1, i])
        out[i] = g * sample.height_at(X, Y) + e[2] + rng.normal(0, NOISE_NM, n)
    return out


def register(strip, T, r0, px_nm, search=SEARCH_PX, step=0.5, margin=8):
    """Translation (nm) of the strip relative to the template, by row-centred SSD over a half-pixel grid
    within +-search px and parabolic refinement. Returns (e_x, e_y, accepted, rms_misfit)."""
    n = T.shape[1]
    S = _rc(strip)[:, margin:n - margin]
    cols = np.arange(margin, n - margin)
    grid = np.arange(-search, search + 1e-9, step)
    ssd = np.empty((len(grid), len(grid)))
    for iy, sy in enumerate(grid):
        rr = (r0 + np.arange(STRIP_ROWS) - sy)[:, None] * np.ones((1, len(cols)))
        for ix, sx in enumerate(grid):
            cc = (cols - sx)[None, :] * np.ones((STRIP_ROWS, 1))
            Tm = map_coordinates(T, [rr, cc], order=3, mode="nearest")
            ssd[iy, ix] = np.sum((S - _rc(Tm)) ** 2)
    iy, ix = np.unravel_index(np.argmin(ssd), ssd.shape)
    if iy in (0, len(grid) - 1) or ix in (0, len(grid) - 1):
        return 0.0, 0.0, False, float(np.sqrt(ssd.min() / S.size))

    def para(a, b, c):
        den = a - 2 * b + c
        return 0.0 if den <= 0 else 0.5 * (a - c) / den
    sx = grid[ix] + step * para(ssd[iy, ix - 1], ssd[iy, ix], ssd[iy, ix + 1])
    sy = grid[iy] + step * para(ssd[iy - 1, ix], ssd[iy, ix], ssd[iy + 1, ix])
    return sx * px_nm, sy * px_nm, True, float(np.sqrt(ssd.min() / S.size))


def run_policy(run, obs, cal, info, every, weighted, sample, ras, T, seed, frame=256):
    """Line-by-line heater-history correction with measured strip references every `every` frames
    (info None: no references). Each visit costs STRIP_ROWS lines; frames are scored on line midpoints.
    Returns frame rows and visit rows."""
    N = len(run.t); px = ras.size_nm / ras.pixels
    p = cal.heathist.raw(obs)
    d = np.stack([np.interp(run.t + 0.25, run.t, run.d[a]) for a in range(3)])
    off = np.zeros(2); P = 0.0 * np.ones(2); tl = 0.0
    frames, visits = [], []
    t0, nf, last_ok = 0, 0, False
    q = cal.hh_q
    while t0 + frame <= N:
        k = np.arange(t0, t0 + frame)
        c = p[:2, k] + off[:, None]
        e = d[:2, k] - c
        m = e.mean(1, keepdims=True)
        frames.append(dict(frame_start=int(t0), shape_nm=float(np.max(np.hypot(*(e - m)))),
                           on_target_nm=float(np.max(np.hypot(*e))), verified=bool(last_ok)))
        t0 += frame; nf += 1
        if info is not None and every and nf % every == 0 and t0 + STRIP_ROWS <= N:
            kk = np.arange(t0, t0 + STRIP_ROWS)
            cmd = p[:2, kk] + off[:, None]
            s = acquire(sample, ras, run, info["r0"], t0, cmd, seed + 7919 * nf)
            ex, ey, ok, mis = register(s, T, info["r0"], px)
            kmid = t0 + STRIP_ROWS // 2
            truth = run.d[:2, kmid] - cmd[:, STRIP_ROWS // 2]
            if ok:
                r = cmd[:, STRIP_ROWS // 2] + np.array([ex, ey]) - p[:2, kmid]
                sig = max(info["crlb_nm"], 1.0)
                for a in range(2):
                    if weighted:
                        P[a] += q[a] * (run.t[kmid] - tl)
                        K = P[a] / (P[a] + sig ** 2)
                        off[a] += K * (r[a] - off[a]); P[a] *= (1 - K)
                    else:
                        off[a] = r[a]
                tl = run.t[kmid]
            visits.append(dict(t=int(t0), accepted=bool(ok), err_nm=float(np.hypot(ex - truth[0], ey - truth[1])) if ok else np.nan,
                               misfit=mis))
            last_ok = ok
            t0 += STRIP_ROWS
    return frames, visits


def acceptance(visits):
    """Fraction of strip visits whose registration was accepted (rejections carry a 1e9 penalty in the
    quantiles, so they must not be counted from the error array)."""
    return float(np.mean([v["accepted"] for v in visits])) if visits else float("nan")


def calibrate_guard(cal, cfg, sample=None, ras=None, n_strips=30, seed=1, max_err_nm=CRLB_MAX_NM):
    """Set the uniqueness threshold on calibration run A only: re-scan n_strips strips spanning the range of
    margins every frame during A, and return the smallest margin above which every strip's 95th-percentile
    registration error is <= max_err_nm (plus the per-strip table)."""
    from .instrument import simulate
    from .observe import observe
    from .programme import Programme
    sample = sample or Sample(); ras = ras or Raster(); px = ras.size_nm / ras.pixels
    T = template(sample, ras)
    run = simulate(Programme.load("A_calibration"), cfg, seed=seed)
    obs = observe(run, sensors=cal.sensors, fix_every_s=None, seed=seed)
    starts = np.arange(WIDE_PX // 8, ras.pixels - STRIP_ROWS - WIDE_PX // 8)
    ms = np.array([local_margin(T, r) for r in starts])
    pick = starts[np.argsort(ms)[np.linspace(0, len(ms) - 1, n_strips).astype(int)]]
    rows = []
    for r0 in pick:
        info = strip_info(T, int(r0), px); info["margin"] = local_margin(T, int(r0))
        _, visits = run_policy(run, obs, cal, info, 1, True, sample, ras, T, seed)
        err = np.array([v["err_nm"] if v["accepted"] else 1e9 for v in visits])
        rows.append(dict(r0=int(r0), margin=info["margin"], lam_min=info["lam_min"],
                         p95_err_nm=float(np.quantile(err, 0.95)), accepted=acceptance(visits)))
    rows.sort(key=lambda d: d["margin"])
    thr = rows[-1]["margin"]
    for i in range(len(rows)):
        if all(r["p95_err_nm"] <= max_err_nm for r in rows[i:]):
            thr = rows[i]["margin"] * 0.999
            break
    return float(thr), rows


POLICIES = {  # name: (strip mode, revisit every n frames, weighted update)
    "no_reference": (None, 0, True),
    "selected_every_frame": ("selected", 1, True),
    "selected_every_4th": ("selected", 4, True),
    "selected_every_frame_reset": ("selected", 1, False),
    "random_every_frame": ("random", 1, True),
    "weak_every_frame": ("weak", 1, True),
    "guarded_random_every_frame": ("guarded_random", 1, True),
}


def evaluate_strips(run, cal, inst_seed, seed, sample=None, ras=None):
    """All strip policies on one test run. Frame rows carry policy, strip properties and 'verified'."""
    from .observe import observe
    sample = sample or Sample(); ras = ras or Raster(); px = ras.size_nm / ras.pixels
    T = template(sample, ras)
    obs = observe(run, sensors=cal.sensors, fix_every_s=None, seed=seed)
    rows, vrows = [], []
    for name, (mode, every, w) in POLICIES.items():
        info = None if mode is None else choose(T, px, np.random.default_rng(1000 + max(inst_seed, 0)), mode=mode)
        fr, vi = run_policy(run, obs, cal, info, every, w, sample, ras, T, seed)
        tag = dict(policy=name, strip_r0=None if info is None else info["r0"],
                   strip_margin=None if info is None else info.get("margin"),
                   strip_passes_guard=None if info is None else bool(info.get("margin", 0) > MARGIN_MIN
                                                                          and info.get("crlb_nm", np.inf) <= CRLB_MAX_NM))
        rows += [dict(**tag, **f) for f in fr]
        vrows += [dict(**tag, **v) for v in vi]
    return rows, vrows


def period_demo(shifts_nm=(10.0, 500.0, 1000.0), seed=3):
    """Static check of absolute identity: register a strip displaced by known shifts, on the supplied
    surface and on the same grating without particles. Reports the estimate and the strip's lock range."""
    ras = Raster(); px = ras.size_nm / ras.pixels; rows = []
    for name, smp in [("grating + particles + terrace", Sample()), ("grating only (no particles)", Sample(n_particles=0))]:
        T = template(smp, ras)
        info = choose(T, px, np.random.default_rng(0), mode="selected", margin_min=0.0)
        lock = repeat_distance(T, info["r0"], px, MARGIN_MIN)
        x, y = ras.coords(); rng = np.random.default_rng(seed)
        for sh in shifts_nm:
            strip = np.stack([smp.height_at(x - sh, np.full_like(x, y[info["r0"] + i])) for i in range(STRIP_ROWS)])
            strip = strip + rng.normal(0, NOISE_NM, strip.shape)
            ex, ey, ok, _ = register(strip, T, info["r0"], px)
            rows.append(dict(surface=name, true_shift_x_nm=sh, estimate_x_nm=ex if ok else None, accepted=ok,
                             lock_range_nm=lock))
    return rows
