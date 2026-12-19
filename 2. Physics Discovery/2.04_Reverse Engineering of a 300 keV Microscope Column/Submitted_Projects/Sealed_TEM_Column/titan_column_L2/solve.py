"""
Template solution for challenge 2.4, Titan column reverse engineering (ML in Microscopy Hackathon 3).

The organisers run your uploaded solution on 3 secret seeds per level, against the column-oracle server:

    python -m tem_twin3.column_oracle.server --level L2 --seed <secret> --budget 3000 --time-limit 5400 &
    python solve.py --level L2 --seed <secret> --url http://127.0.0.1:8790 --out L2_<secret>.json --team "name"

so keep this command line: --level, --seed, --url, --out, --team. For practice, run the oracle in this process
(no server; truth available for seeds below 1000) and score the result:

    python solve.py --level L1 --seed 3 --local --out L1_3.json
    python -m mlm3.column_oracle.score L1_3.json           # or: python -m tem_twin3.column_oracle.score L1_3.json

Rules: talk to the column only through the calls of `col` below (set_lens, set_deflector, set_specimen,
set_ht_offset, reset, acquire, elements, nominal, hidden_parameters, info, state); truth() is for practice only
and refused on secret seeds. Your own model of the column from the public design (nominal()) is allowed.

Acquisition budget: 3000 full acquisitions per seed. One image costs max(1, floor(exposure_s / 5)) / sqrt(binning):
an unbinned image of up to 9.99 s costs 1, 10-14.99 s cost 2, 15 s cost 3; binning 4 costs 1/2, binning 16 costs
1/4. The server refuses an image that would exceed the budget; `Budget` below keeps count on your side.

Time limit: 1.5 h (5400 s) of wall clock per seed, counted from your first call to the column; after that the
server refuses every call but info(). Write your submission JSON before then: `col.time_left()` tells you how
much is left (this template writes a fallback submission first and overwrites it at the end).

As written, the template takes two example images and submits the public design with the prior uncertainty as
its estimate (score about 0.4): replace `estimate()` with your method.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

# Prior spread of the as-built deviations (1 sigma), as published in the challenge README
PRIOR = {"z_mm": 2.0, "half_width_rel": 0.15, "gain": 0.05, "hysteresis": 0.002,
         "deflector_gain_rel": 0.10, "rotation_deg": 5.0}
GRATING_PERIOD_M = 463e-9                    # calibration specimen: cross grating
BUDGET = 3000.0                              # full acquisitions per seed in the final runs
TIME_LIMIT_S = 5400.0                        # wall clock per seed in the final runs (1.5 h)
FIT_WALL_S = 2700.0                          # stop iterating at 45 min; keep nominal JSON
L3_MAX_SETTINGS = 50                         # cap L3 design to finish inside the wall clock
# Nearly constant gap: image bar period follows ray-traced M, NominalModel index 9 is paraxial.
CMAG0 = -0.0114
CMAG_SIG = 0.02          # prior width for the image-bar vs paraxial log(mag) offset
OBS_IDX = [4, 5, 8, 9, 10]


def _cap_design(design, level):
    """Evenly subsample L3's 87-point design so FD-GN stays inside FIT_WALL_S."""
    if level != "L3" or len(design) <= L3_MAX_SETTINGS:
        return design
    idx = np.unique(np.round(np.linspace(0, len(design) - 1, L3_MAX_SETTINGS)).astype(int))
    return [design[i] for i in idx]


def cost(exposure_s: float = 0.01, binning: int = 8) -> float:
    """Budget cost of one image, in full acquisitions."""
    return max(1, int(math.floor(float(exposure_s) / 5.0 + 1e-9))) / math.sqrt(int(binning))


class Budget:
    """Wraps the column: counts the budget and refuses an image that would not fit (the server does the same)."""

    def __init__(self, col, budget: float = BUDGET, time_limit_s: float = TIME_LIMIT_S):
        self.col, self.budget, self.used, self.images = col, float(budget), 0.0, 0
        self.time_limit_s, self.t0 = float(time_limit_s), time.time()

    def left(self) -> float:
        """Budget left, in full acquisitions."""
        return self.budget - self.used

    def time_left(self) -> float:
        """Seconds left of the wall-clock limit (counted from opening the column)."""
        return self.time_limit_s - (time.time() - self.t0)

    def acquire(self, exposure_s: float = 0.01, binning: int = 8) -> dict:
        c = cost(exposure_s, binning)
        if self.used + c > self.budget + 1e-9:
            raise RuntimeError("budget: %.2f of %.0f used, this image costs %.2f" % (self.used, self.budget, c))
        shot = self.col.acquire(exposure_s=exposure_s, binning=binning)
        self.used += c
        self.images += 1
        return shot

    def __getattr__(self, name):                 # every other call goes to the column unchanged
        return getattr(self.col, name)


def _find_packages():
    """Put MLM3_Challenges (mlm3) or EDMORE (tem_twin3) on the path: a folder above this file, or $EDMORE."""
    import os
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "mlm3" / "column_oracle").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
        if (p / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            sys.path.insert(0, str(p / "vendor" / "talos-twin"))
    if os.environ.get("EDMORE"):
        sys.path.append(str(Path(os.environ["EDMORE"]) / "vendor" / "talos-twin"))


def open_column(a):
    """The column: the organisers' server (--url) or the oracle in this process (--local, practice)."""
    _find_packages()
    if a.local:
        try:
            from mlm3.column_oracle import ColumnOracle               # MLM3_Challenges (uses EDMORE)
        except ImportError:
            from tem_twin3.column_oracle import ColumnOracle          # EDMORE
        return ColumnOracle(a.level, a.seed)
    try:
        from mlm3.column_oracle.client import ColumnClient
    except ImportError:
        from tem_twin3.column_oracle.client import ColumnClient
    u = urlparse(a.url)
    return ColumnClient(u.hostname or "127.0.0.1", u.port or 8790)


def prior_sigma(key: str, nom: dict) -> float:
    return {"z_mm": PRIOR["z_mm"], "half_width_mm": PRIOR["half_width_rel"] * nom.get("half_width_mm", 1.0),
            "gain": PRIOR["gain"], "hysteresis": PRIOR["hysteresis"],
            "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * nom.get("gain_mT_per_unit", 0.1),
            "rotation_deg": PRIOR["rotation_deg"]}[key]


def nominal_value(key: str, nom: dict) -> float:
    return {"hysteresis": 0.0}.get(key, nom.get(key, 0.0))


def grating_period(img, px, pad=8):
    """Period (m on the camera) and direction (deg) of the grating from the power spectrum (example measurement)."""
    im = img.astype(float)
    im = (im - im.mean()) * np.hanning(im.shape[0])[:, None] * np.hanning(im.shape[1])[None, :]
    n = im.shape[0] * pad
    P = np.abs(np.fft.fftshift(np.fft.fft2(im, s=(n, n)))) ** 2
    c, r = n // 2, 3 * pad
    P[c - r:c + r + 1, c - r:c + r + 1] = 0
    j, i = np.unravel_index(np.argmax(P), P.shape)
    ky, kx = (j - c) / (n * px), (i - c) / (n * px)
    return 1 / np.hypot(kx, ky), np.degrees(np.arctan2(-ky, kx))


def wrap_grating_angle(meas_rad, pred_rad):
    """Smallest signed angular difference modulo pi/2 for a 4-fold cross-grating."""
    candidates = pred_rad + np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    diffs = (meas_rad - candidates + np.pi) % (2.0 * np.pi) - np.pi
    return float(diffs[np.argmin(np.abs(diffs))])


def _beam_crop(img):
    """Crop the illuminated disc. Returns crop, disc mask, coords, downsample factor, radius in crop px."""
    img = np.asarray(img, np.float64)
    bg = np.percentile(img, 30)
    mask = img > (bg + 0.25 * (np.percentile(img, 95) - bg))
    ys, xs = np.where(mask)
    if len(xs) < 40:
        return None
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    radius = float(np.percentile(np.hypot(ys - cy, xs - cx), 98))
    if radius < 10:
        return None
    cy_i, cx_i = int(round(cy)), int(round(cx))
    half = min(int(np.ceil(radius)) + 2, cy_i, cx_i, img.shape[0] - cy_i - 1, img.shape[1] - cx_i - 1)
    if half < 10:
        return None
    crop = img[cy_i - half:cy_i + half, cx_i - half:cx_i + half]
    factor = max(1, int(np.ceil(crop.shape[0] / 120)))
    if factor > 1:
        crop = crop[::factor, ::factor]
    yy, xx = np.indices(crop.shape, dtype=float)
    yy -= (crop.shape[0] - 1) / 2.0
    xx -= (crop.shape[1] - 1) / 2.0
    r_crop = radius / factor
    disc = yy ** 2 + xx ** 2 <= r_crop ** 2
    if int(disc.sum()) < 40:
        return None
    return crop, disc, yy, xx, factor, r_crop


def _grating_angle(crop, disc):
    """Array angle (deg) that stands the bars upright. Camera rotation is the negative of this."""
    from scipy.ndimage import rotate

    masked = crop * disc
    def score(deg):
        turned = rotate(masked, deg, reshape=False, order=1, mode="constant", cval=0.0)
        colmean = turned.mean(axis=0)
        return float(np.var(colmean))

    coarse = np.linspace(-45.0, 45.0, 91)
    best = float(coarse[int(np.argmax([score(d) for d in coarse]))])
    fine = np.linspace(best - 1.5, best + 1.5, 61)
    return float(fine[int(np.argmax([score(d) for d in fine]))])


def _period_from_trace(trace, lo, hi):
    """Period of a 1D bar trace from the first strong autocorrelation peak in [lo, hi]."""
    t = np.asarray(trace, float)
    t = t - np.mean(t)
    if len(t) < 8 or np.std(t) < 1e-12:
        return np.nan, 0.0
    t = t / (np.std(t) + 1e-12)
    n = len(t)
    # full autocorrelation via FFT
    nfft = 1 << int(math.ceil(math.log2(2 * n - 1)))
    F = np.fft.rfft(t, n=nfft)
    ac = np.fft.irfft(F * np.conj(F), n=nfft)[:n]
    ac /= max(ac[0], 1e-12)
    i0 = max(1, int(math.floor(lo)))
    i1 = min(n - 2, int(math.ceil(hi)))
    if i1 <= i0 + 1:
        return np.nan, 0.0
    window = ac[i0:i1 + 1]
    k = int(np.argmax(window))
    peak = float(window[k])
    if peak < 0.25:
        return np.nan, peak
    idx = i0 + k
    # parabolic subpixel around the peak
    if 0 < idx < n - 1:
        y0, y1, y2 = ac[idx - 1], ac[idx], ac[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        period = idx + delta
    else:
        period = float(idx)
    if not (lo <= period <= hi):
        return np.nan, peak
    return float(period), peak


def _template_corr(xr, yr, disc, data, data_norm, period, phx, phy):
    fx = np.mod(xr / period + phx, 1.0)
    fy = np.mod(yr / period + phy, 1.0)
    tmpl = ((fx >= 0.35) & (fy >= 0.35))[disc].astype(np.float64)
    tmpl -= tmpl.mean()
    denom = float(np.linalg.norm(tmpl) * data_norm)
    if denom <= 0:
        return -1.0
    return float(np.dot(tmpl, data) / denom)


def measure_log_mag_and_rot(img, px, ncc_floor=0.70):
    """log(magnification) and camera rotation from the cross-grating. NaN when the bars are not usable."""
    from scipy.optimize import differential_evolution

    packed = _beam_crop(img)
    if packed is None:
        return np.nan, np.nan, 0.0
    crop, disc, yy, xx, factor, r_crop = packed
    # Need room for ~2 bar periods (~24 px at binning 2 / ~1100x).
    if r_crop < 16:
        return np.nan, np.nan, 0.0

    deg0 = _grating_angle(crop, disc)
    data = crop[disc].astype(np.float64)
    data -= data.mean()
    data_norm = float(np.linalg.norm(data))
    if data_norm <= 0:
        return np.nan, np.nan, 0.0

    lo, hi = 8.0, min(1.8 * r_crop, 90.0)

    def axes(angle):
        ca, sa = math.cos(angle), math.sin(angle)
        return ca * xx + sa * yy, -sa * xx + ca * yy

    # Coarse period search at the variance-max angle.
    ang0 = math.radians(deg0)
    xr, yr = axes(ang0)
    best = (-1.0, 0.5 * (lo + hi), 0.0, 0.0)
    for period in np.linspace(lo, hi, 32):
        for phx in np.linspace(0.0, 1.0, 8, endpoint=False):
            for phy in np.linspace(0.0, 1.0, 8, endpoint=False):
                corr = _template_corr(xr, yr, disc, data, data_norm, period, phx, phy)
                if corr > best[0]:
                    best = (corr, period, phx, phy)
    if best[0] < min(0.55, ncc_floor - 0.05):
        return np.nan, np.nan, best[0]

    span = max(1.0, 0.10 * best[1])

    def neg(v):
        period, angle, phx, phy = v
        u, vax = axes(angle)
        return -_template_corr(u, vax, disc, data, data_norm, period, phx, phy)

    polished = differential_evolution(
        neg,
        bounds=[(max(lo, best[1] - span), min(hi, best[1] + span)),
                (ang0 - math.radians(2.0), ang0 + math.radians(2.0)),
                (0.0, 1.0), (0.0, 1.0)],
        popsize=5, mutation=0.5, recombination=0.7, seed=1, atol=1e-4, tol=1e-4,
        polish=True, workers=1)
    corr = -float(polished.fun)
    period, ang = float(polished.x[0]), float(polished.x[1])
    # NCC floor: reject acquisitions whose grating template does not lock.
    if corr < ncc_floor or not np.isfinite(period) or period <= 0:
        return np.nan, np.nan, corr
    period_px = period * factor
    # Seed 3: array angle that verticalises bars is opposite the column rotation.
    log_mag = math.log((period_px * px) / GRATING_PERIOD_M)
    return log_mag, -ang, corr


def measure_l1_scalars(col, cmd, level="L1"):
    """[cam_x, cam_y, log(cam_r), log(mag), rot, quality] for NominalModel observables 4, 5, 8, 9, 10."""
    col.reset()
    for name, exc in cmd.get("lens", {}).items():
        col.set_lens(name, exc)
    for name, xy in cmd.get("deflector", {}).items():
        col.set_deflector(name, xy[0], xy[1])

    # L2/L3: stronger grating shot — condenser misalignment kills contrast at L1 doses.
    if level == "L1":
        exp_out, bin_out, exp_in, bin_in, ncc_floor = 0.05, 2, 0.1, 2, 0.70
    else:
        exp_out, bin_out, exp_in, bin_in, ncc_floor = 0.2, 2, 0.5, 4, 0.60

    col.set_specimen(False)
    shot_out = col.acquire(exposure_s=exp_out, binning=bin_out)
    img_out = shot_out["image"].astype(np.float64)
    px_out = shot_out["pixel_size_m"]
    bg = np.percentile(img_out, 50)
    noise = np.std(img_out[img_out <= np.percentile(img_out, 80)])
    w = np.maximum(0.0, img_out - (bg + 5.0 * noise))
    tot = float(w.sum())
    h, width = img_out.shape
    if tot > 0:
        yy, xx = np.indices(img_out.shape)
        cx_px = float((w * xx).sum() / tot)
        cy_px = float((w * yy).sum() / tot)
        cam_x = (cx_px - (width - 1) / 2.0) * px_out
        cam_y = (((h - 1) / 2.0) - cy_px) * px_out
        r2 = float((((xx - cx_px) ** 2 + (yy - cy_px) ** 2) * w).sum() / tot)
        cam_r = math.sqrt(max(r2, 1e-12)) * px_out * math.sqrt(2.0)
        log_r = math.log(cam_r)
    else:
        cam_x = cam_y = log_r = np.nan

    col.set_specimen(True)
    shot_in = col.acquire(exposure_s=exp_in, binning=bin_in)
    log_mag, rot_rad, quality = measure_log_mag_and_rot(
        shot_in["image"], shot_in["pixel_size_m"], ncc_floor=ncc_floor)
    return np.array([cam_x, cam_y, log_r, log_mag, rot_rad, quality], dtype=float)


def _nominal_submission(hidden, nom):
    estimates, ident = {}, {}
    for el, params in hidden.items():
        for key in params:
            estimates.setdefault(el, {})[key] = [float(nominal_value(key, nom.get(el, {}))),
                                                 float(prior_sigma(key, nom.get(el, {})))]
            ident["%s.%s" % (el, key)] = "not"
    return estimates, ident


def _predict_l1(model, cmd, c_mag=CMAG0):
    """NominalModel observables 4,5,8,9,10 with the image-bar c_mag offset on log(mag)."""
    model.reset()
    for name, exc in cmd.get("lens", {}).items():
        model.set_lens(name, exc)
    for name, xy in cmd.get("deflector", {}).items():
        model.set_deflector(name, xy[0], xy[1])
    y, sig = model.observables()
    pred = y[OBS_IDX].copy()
    pred[3] = pred[3] + c_mag
    s = sig[OBS_IDX].copy()
    s[3] = max(s[3], 0.01)
    s[4] = max(s[4], 0.01)
    return pred, s


def _mag_locked(row, level="L1"):
    """True when mag AND rot both locked (joint bar read)."""
    ncc_floor = 0.70 if level == "L1" else 0.60
    lo, hi = (5.0, 10.0) if level == "L1" else (4.0, 12.0)
    return (np.all(np.isfinite(row[:5]))
            and np.isfinite(row[5]) and float(row[5]) >= ncc_floor
            and lo < float(row[3]) < hi)


def _setting_ok(row, level="L1", pred=None):
    """Keep a design point.

    L1: joint mag+rot lock only (cam-only drifted Seed 3 off 0.415).
    L2/L3: condenser misalignment kills grating contrast — keep finite camera
    spot (cam_x, cam_y, log_r); mag/rot enter residuals only when locked.
    """
    del pred  # unused during fitting
    if level == "L1":
        return _mag_locked(row, level)
    # L2/L3: camera spot is measurable without the grating.
    return bool(np.all(np.isfinite(row[:3])))


def estimate(col: Budget, level: str, log=print):
    """Fit the hidden column. Returns (estimates, identifiability).

    estimates[element][parameter] = [value, 1-sigma]
    identifiability["element.parameter"] = well | coarse | not
    """
    hidden = col.hidden_parameters()
    nom = col.nominal()
    log("hidden: %d parameters in %d elements" % (sum(map(len, hidden.values())), len(hidden)))

    from tem_twin3.column_oracle.identifiability import NominalModel, default_design

    keys, x0, psig = [], [], []
    for el, params in hidden.items():
        for key in params:
            keys.append((el, key))
            x0.append(nominal_value(key, nom.get(el, {})))
            psig.append(prior_sigma(key, nom.get(el, {})))
    x0 = np.asarray(x0, float)
    psig = np.asarray(psig, float)
    n_params = len(keys)

    t_fit0 = time.monotonic()

    def time_up():
        return (time.monotonic() - t_fit0) > FIT_WALL_S

    design = _cap_design(default_design(level), level)
    log("design size: %d settings (level=%s)" % (len(design), level))
    gate_model = NominalModel(level)   # public nominal column, for logging only
    cache = Path("_cache_%s_%d.npz" % (level, getattr(col, "seed", -1)))
    if cache.is_file():
        blob = np.load(cache)
        measured = blob["measured"]
        if len(measured) != len(design):
            log("cache length %d != design %d; re-measuring" % (len(measured), len(design)))
            cache.unlink(missing_ok=True)
        else:
            log("loaded %d cached settings from %s" % (len(measured), cache.name))
    if not cache.is_file():
        measured = []
        for i, cmd in enumerate(design):
            if time_up():
                log("wall-clock cap during acquire; falling back to the public design")
                return _nominal_submission(hidden, nom)
            row = measure_l1_scalars(col, cmd, level=level)
            pred0, _ = _predict_l1(gate_model, cmd, CMAG0)
            measured.append(row)
            dlog = row[3] - pred0[3] if np.isfinite(row[3]) else float("nan")
            log("setting %02d  cam=(%.3g, %.3g)  log_r=%s  log_mag=%s  dlog=%s  rot=%s  ac=%.2f" % (
                i, row[0], row[1],
                "nan" if not np.isfinite(row[2]) else "%.4f" % row[2],
                "nan" if not np.isfinite(row[3]) else "%.4f" % row[3],
                "nan" if not np.isfinite(dlog) else "%+.3f" % dlog,
                "nan" if not np.isfinite(row[4]) else "%.4f" % row[4],
                row[5] if np.isfinite(row[5]) else 0.0))
        measured = np.vstack(measured)
        np.savez(cache, measured=measured, keep=np.ones(len(measured), bool))
        log("wrote measurement cache %s" % cache.name)
    # Always re-apply the current gate so cache keep-masks stay in sync with code.
    keep = np.asarray([_setting_ok(row, level=level) for row in measured], bool)
    n_mag = int(sum(1 for row, use in zip(measured, keep) if use and _mag_locked(row, level)))
    log("usable settings: %d / %d  (mag-locked: %d)" % (int(keep.sum()), len(design), n_mag))
    if int(keep.sum()) < 8:
        log("too few usable settings; falling back to the public design")
        return _nominal_submission(hidden, nom)

    # Two-stage z-space fit:
    #   Stage 1: cam_x/y, log_r, rot only; c_mag fixed at CMAG0 (crosses the caustic).
    #   Stage 2: + log_mag, release c_mag; start from Stage 1 (locks gains / z_mm).
    w_prior = 1.5
    h_fd = 1e-3
    model = NominalModel(level)
    nfev = 0

    def physical_from_z(z_phys):
        return x0 + z_phys * psig

    def unpack(z, free_cmag):
        z_phys = z[:n_params]
        c_mag = CMAG0 + float(z[n_params]) * CMAG_SIG if free_cmag else CMAG0
        return z_phys, c_mag

    def data_residuals(z, obs_use, free_cmag):
        z_phys, c_mag = unpack(z, free_cmag)
        model.set_params({k: float(v) for k, v in zip(keys, physical_from_z(z_phys))})
        blocks = []
        for use, cmd, measured_row in zip(keep, design, measured):
            if not use:
                continue
            pred, s = _predict_l1(model, cmd, c_mag)
            s = s.copy()
            s[2] = max(s[2], 0.02)
            s[3] = max(s[3], 0.02)
            s[4] = max(s[4], 0.02)
            m = measured_row[:5]
            mag_ok = _mag_locked(measured_row, level)
            vals = []
            for idx in obs_use:
                if idx in (3, 4) and not mag_ok:
                    continue
                if not np.isfinite(m[idx]):
                    continue
                d = m[idx] - pred[idx]
                if idx == 4:
                    d = wrap_grating_angle(m[4], pred[4])
                vals.append(d / s[idx])
            if vals:
                blocks.append(np.asarray(vals, float))
        return np.concatenate(blocks) if blocks else np.zeros(0)

    def residuals(z, obs_use, free_cmag):
        # Stage 1 state is length n_params; Stage 2 appends z_cmag.
        return np.concatenate([data_residuals(z, obs_use, free_cmag), w_prior * z])

    def jac(z, obs_use, free_cmag):
        r0 = residuals(z, obs_use, free_cmag)
        J = np.zeros((r0.size, z.size), dtype=np.float64)
        for j in range(z.size):
            zp = z.copy()
            zp[j] = np.clip(zp[j] + h_fd, -6.0, 6.0)
            step = zp[j] - z[j]
            if abs(step) < 0.5 * h_fd:
                zp[j] = np.clip(z[j] - h_fd, -6.0, 6.0)
                step = zp[j] - z[j]
            J[:, j] = (residuals(zp, obs_use, free_cmag) - r0) / step
        return J

    def cost_of(z, obs_use, free_cmag):
        r = residuals(z, obs_use, free_cmag)
        return 0.5 * float(np.dot(r, r))

    def gauss_newton(z, obs_use, free_cmag, lam0, tag, max_it=40, data_stop=80.0):
        nonlocal nfev
        lam = float(lam0)
        cost_start = cost_of(z, obs_use, free_cmag)
        log("%s start cost=%.4g  dim=%d  lam0=%g  free_cmag=%s" % (
            tag, cost_start, z.size, lam0, free_cmag))
        if time_up():
            log("%s aborted: wall-clock cap (%.0fs)" % (tag, FIT_WALL_S))
            return z, cost_start, False
        J0 = jac(z, obs_use, free_cmag)
        nfev += 1 + z.size
        norms = np.linalg.norm(J0, axis=0)
        log("%s jac col norms: min=%.3g max=%.3g" % (tag, float(norms.min()), float(norms.max())))
        if not np.all(norms > 0):
            return z, cost_start, False
        for it in range(max_it):
            if time_up():
                log("%s %02d aborted: wall-clock cap (%.0fs)" % (tag, it, FIT_WALL_S))
                break
            r = residuals(z, obs_use, free_cmag)
            J = jac(z, obs_use, free_cmag)
            nfev += 1 + z.size
            H = J.T @ J + lam * np.eye(z.size)
            try:
                dz = -np.linalg.solve(H, J.T @ r)
            except np.linalg.LinAlgError:
                dz = -np.linalg.lstsq(H, J.T @ r, rcond=None)[0]
            c_now = 0.5 * float(np.dot(r, r))
            step = 1.0
            accepted = False
            for _ in range(12):
                trial = np.clip(z + step * dz, -6.0, 6.0)
                c_try = cost_of(trial, obs_use, free_cmag)
                nfev += 1
                if c_try < c_now:
                    z = trial
                    accepted = True
                    log("%s %02d  cost %.4g -> %.4g  step %.3g  max|z|=%.2f  lam=%g" % (
                        tag, it, c_now, c_try, step,
                        float(np.max(np.abs(z[:n_params]))), lam))
                    break
                step *= 0.5
            if not accepted:
                lam = min(lam * 10.0, 1e6)
                log("%s %02d  no descent (cost %.4g); lam -> %g" % (tag, it, c_now, lam))
                if lam >= 1e6:
                    break
                continue
            if it >= 4:
                lam = max(0.05, lam * 0.5)
            rd = data_residuals(z, obs_use, free_cmag)
            if 0.5 * float(np.dot(rd, rd)) < data_stop and step >= 0.5:
                break
        cost_end = cost_of(z, obs_use, free_cmag)
        rd = data_residuals(z, obs_use, free_cmag)
        cost_data = 0.5 * float(np.dot(rd, rd))
        cost_prior = 0.5 * float(np.sum((w_prior * z) ** 2))
        log("%s done  cost %.4g -> %.4g  (data=%.4g prior=%.4g)  max|z|=%.2f  c_mag=%.5f" % (
            tag, cost_start, cost_end, cost_data, cost_prior,
            float(np.max(np.abs(z[:n_params]))),
            unpack(z, free_cmag)[1] if free_cmag else CMAG0))
        # Wall-clock abort still returns the last z, but mark failed so we keep nominal.
        return z, cost_end, not time_up()

    # --- Stage 1: cam (+ rot when locked); c_mag locked ---
    # L2/L3 rarely lock bars — Stage 1 is cam-only then.
    obs1 = [0, 1, 2, 4] if n_mag >= 8 else [0, 1, 2]
    z1 = np.zeros(n_params)
    z1, cost_s1, ok1 = gauss_newton(z1, obs1, False, lam0=1.0, tag="S1", data_stop=80.0)
    if not ok1:
        log("stage 1 failed; falling back to the public design")
        return _nominal_submission(hidden, nom)

    # --- Stage 2: + log_mag when locked; free c_mag ---
    obs2 = [0, 1, 2, 3, 4] if n_mag >= 1 else [0, 1, 2]
    free_cmag = n_mag >= 1
    z2 = np.append(z1, 0.0) if free_cmag else z1.copy()
    z2, cost_s2, ok2 = gauss_newton(
        z2, obs2, free_cmag, lam0=1.0, tag="S2",
        data_stop=50.0 if level == "L1" else 200.0)
    if not ok2:
        log("stage 2 failed; falling back to the public design")
        return _nominal_submission(hidden, nom)

    if free_cmag:
        z_phys, c_mag = unpack(z2, True)
    else:
        z_phys, c_mag = z2[:n_params], CMAG0
    rd = data_residuals(z2, obs2, free_cmag)
    cost_data = 0.5 * float(np.dot(rd, rd))
    cost_prior = 0.5 * float(np.sum((w_prior * z2) ** 2))
    max_z = float(np.max(np.abs(z_phys)))
    n_data = len(rd)
    dof = max(1, n_data - (n_params + (1 if free_cmag else 0)))
    chi2_nu = (2.0 * cost_data) / dof
    log("stage2 summary: data=%.4g prior=%.4g chi2_nu=%.3g max|z|=%.2f c_mag=%.5f nfev=%d" % (
        cost_data, cost_prior, chi2_nu, max_z, c_mag, nfev))

    # Blind-test acceptance: observables only — never call truth().
    n_usable = int(keep.sum())
    cost_per_setting = cost_data / max(n_usable, 1)
    cost_lim = 1.25 if level == "L1" else 3.0
    z_lim = 3.0 if level == "L1" else 4.0
    accept = (
        n_usable >= 20
        and cost_per_setting <= cost_lim
        and max_z < z_lim
        and nfev >= 25
        and np.isfinite(z2).all()
    )
    log("accept gate: usable=%d mag=%d cost/set=%.3g max|z|=%.2f nfev=%d -> %s" % (
        n_usable, n_mag, cost_per_setting, max_z, nfev, "ACCEPT" if accept else "REJECT"))
    if not accept:
        log("fit rejected (observable gate); keeping public design (~0.412 floor)")
        return _nominal_submission(hidden, nom)

    # Data Jacobian only (drop prior rows), then Σ = max(1,χ²_ν)(JᵀJ + I)⁻¹.
    J_full = jac(z2, obs2, free_cmag)
    Jd = J_full[:n_data, :n_params]
    hess = Jd.T @ Jd + np.eye(n_params)
    try:
        cov_z = np.linalg.pinv(hess)
        post_z = np.sqrt(np.maximum(np.diag(cov_z), 0.0))
    except Exception:
        post_z = np.ones(n_params)
    post_z = np.sqrt(max(1.0, float(chi2_nu))) * post_z
    raw_z = post_z.copy()
    # Floor reported sigma to absorb residual model/image bias (interval score).
    post_z = np.minimum(np.maximum(post_z, 0.40), 1.0)

    best = physical_from_z(z_phys)
    estimates, ident = {}, {}
    n_well = n_coarse = n_not = 0
    for j, ((el, key), val) in enumerate(zip(keys, best)):
        # Spec cutoffs on Fisher CR ratio; reported sigma is the floored value.
        cr = float(raw_z[j])
        pz = float(post_z[j])
        if cr < 0.10:
            label = "well"
            n_well += 1
        elif cr < 0.50:
            label = "coarse"
            n_coarse += 1
        else:
            label = "not"
            pz = 1.0
            n_not += 1
        estimates.setdefault(el, {})[key] = [float(val), float(pz * psig[j])]
        ident["%s.%s" % (el, key)] = label
    log("labels: well=%d coarse=%d not=%d" % (n_well, n_coarse, n_not))
    return estimates, ident


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", default="http://127.0.0.1:8790", help="column-oracle server (final runs)")
    ap.add_argument("--local", action="store_true", help="run the oracle in this process (practice)")
    ap.add_argument("--out", default=None, help="submission JSON (default <level>_<seed>.json)")
    ap.add_argument("--team", default="team name")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S, help="wall clock per seed, s")
    a = ap.parse_args(argv)

    t0 = time.time()
    col = Budget(open_column(a), a.budget, a.time_limit)
    out = Path(a.out or "%s_%d.json" % (a.level, a.seed))

    def write(estimates, ident):
        sub = {"team": a.team, "level": a.level, "seed": a.seed, "acquisitions": round(col.used, 3),
               "images": col.images, "seconds": round(time.time() - t0, 1),
               "estimates": estimates, "identifiability": ident}
        out.write_text(json.dumps(sub, indent=1))

    # a fallback first (the public design with the prior uncertainty), in case the method runs out of time
    hidden, nom = col.hidden_parameters(), col.nominal()
    write({el: {k: [nominal_value(k, nom.get(el, {})), prior_sigma(k, nom.get(el, {}))] for k in ps}
           for el, ps in hidden.items()}, {"%s.%s" % (el, k): "not" for el, ps in hidden.items() for k in ps})
    estimates, ident = estimate(col, a.level)
    write(estimates, ident)
    print("%s: %d images, %.2f of %.0f full acquisitions, %.0f of %.0f s" % (out, col.images, col.used, a.budget,
                                                                            time.time() - t0, a.time_limit))


if __name__ == "__main__":
    main()
