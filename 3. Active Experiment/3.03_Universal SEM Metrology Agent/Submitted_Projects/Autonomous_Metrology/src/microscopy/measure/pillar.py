"""Metalens test-field pillar top diameter (strategy um-lens-pillar-diameter.md; build-order package 9, lattice fold).

1. Focus and read the lattice at 15 um exactly as um-lens-period does; tune focus and stigY there on the lattice's
   fundamental amplitude (affine in sigma^2, as for the grating duty).
2. Zoom so a period is ~70 px (~14 periods across).
3. Fold every pixel into one unit cell with the measured lattice vectors and the fundamental's phase (pillar centres
   sit at its maxima), so a few hundred pillars build one finely sampled radial profile I(rho).
4. Fit the outer edge with the half-rim step (edges.fit_halfrim_step: erf + a rim that ends at the edge, the one-edge
   form of fit_box). diameter = 2 R. The pad's fit_step (free full-Gaussian rim) hit its evaluation limit on fake seed 3
   and settled at +8 % (rms 1168 vs 123 for the half-rim model).

Polarity: pillars are taken to be the bright discs (true on the fake; on live frames the strategy reads them bright).
The disc's blur moves the 50 % contour in by about sigma^2 / 2R (0.1 px at R = 15 px), below the tolerance; not
corrected.
"""

from __future__ import annotations

import math

import numpy as np

from microscopy import trace
from microscopy.instrument import Instrument
from microscopy.measure import edges, lattice, sharpen
from microscopy.types import Result


def _api():
    from microscopy import measure as m

    return m


def _kvecs(lat: lattice.Lattice) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(lat.angle), math.sin(lat.angle)
    return np.array([c, s]) / lat.a_x, np.array([-s, c]) / lat.a_y  # cycles / px


def fold_frame(img: np.ndarray, pixel: float, min_px: float, max_px: float) -> dict:
    lat = lattice.measure_lattice(img, min_px, max_px)
    if lat is None:
        return {"ok": False, "why": "no lattice"}
    a = np.asarray(img, np.float64)
    pre = lat.prep if lat.prep is not None else lattice._prep(img)  # measure_lattice computed it already
    k1, k2 = _kvecs(lat)
    k1 = lattice._refine(pre, k1, 2e-4)
    k2 = lattice._refine(pre, k2, 2e-4)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    z = a - a.mean()
    amp, fu = [], []
    for k in (k1, k2):
        ph = k[0] * xx + k[1] * yy
        c = np.sum(z * np.exp(-2j * np.pi * ph))
        amp.append(abs(c) / z.size)
        u = ph + np.angle(c) / (2 * np.pi)
        fu.append(u - np.round(u))
    # displacement from the nearest pillar centre: fractional coords times the real-space basis (dual of k1, k2)
    K = np.array([k1, k2])
    A = np.linalg.inv(K)  # columns are the real-space basis vectors in px
    dx = A[0, 0] * fu[0] + A[0, 1] * fu[1]
    dy = A[1, 0] * fu[0] + A[1, 1] * fu[1]
    rho = np.hypot(dx, dy).ravel()
    period = float(np.mean([1 / np.linalg.norm(k1), 1 / np.linalg.norm(k2)]))
    base = {"lattice_ok": True, "period_px": period, "cost": float(-np.log(max(amp[0] * amp[1], 1e-12)) / 2),
            "snr": lat.snr, "pixel": pixel, "ortho_err_deg": lat.ortho_err_deg}
    rmax = 0.5 * period
    keep = rho < rmax
    nb = int(rmax / 0.25)
    idx = np.minimum((rho[keep] / 0.25).astype(int), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    prof = np.bincount(idx, weights=a.ravel()[keep], minlength=nb) / np.maximum(cnt, 1)
    r = (np.arange(nb) + 0.5) * 0.25
    ok = cnt > 20
    r, prof = r[ok], prof[ok]
    if r.size < 20:
        return {**base, "ok": False, "why": "too few folded samples"}
    lo, hi = np.percentile(prof, 5), np.percentile(prof, 95)
    inside = np.flatnonzero(prof > (lo + hi) / 2)
    if inside.size == 0:
        return {**base, "ok": False, "why": "no bright disc in the fold"}
    R0 = float(r[inside[-1]])

    sel = (r > R0 - 12) & (r < R0 + 12)
    R, sig, rms, fit_ok = edges.fit_halfrim_step(r[sel], prof[sel], R0)
    if not fit_ok:
        return {**base, "ok": False, "why": "edge fit failed"}
    return {**base, "ok": True, "d_px": 2 * R, "W_px": 2 * R, "sigma_px": sig, "rms": rms}


def solve_pillar(inst: Instrument) -> Result:
    m = _api()
    g = m.Gates()
    tol = 0.03
    hfw = m.FOV_M["um-lens-pillar-diameter"]
    pix = hfw / 1024
    min_px, max_px = max(0.135e-6 / pix, 5.0), 1.4e-6 / pix
    m._set(inst, "15 um view", mag=0.127 / hfw, res=m.RES, dwell=m.FOCUS_DWELL)
    foc, last = m.lattice_focus_frame(inst, min_px, max_px)
    img, ro = last or m._frame(inst, "lattice frame")  # the focus step's last frame, if taken at the focus it left
    def tune15(im, px):
        # At 15 um a pillar is only ~15-30 px across and its edge often does not fit; then the blur is unknown, so
        # sigma reads inf and sharpen tunes. The parabola uses the lattice harmonic cost, which needs no edge.
        fr = fold_frame(im, px, min_px, max_px)
        return {**fr, "ok": fr.get("lattice_ok", False), "sigma_px": fr.get("sigma_px", math.inf),
                "W_px": fr.get("W_px", 0.0)}

    f15 = tune15(img, m._pixel(ro))
    if not f15.get("ok"):
        return Result({}, 0.0, f"no pillar lattice ({f15.get('why')})", debug={"focus": foc})
    tuned, _ = sharpen.sharpen(inst, f15, tune15, tol)
    P0 = f15["period_px"] * f15["pixel"]
    hfw = float(np.clip(1024 * P0 / 70, 4e-6, 15e-6))
    m._set(inst, "fold view", mag=0.127 / hfw, dwell=m.MEASURE_DWELL)
    pz = hfw / 1024
    zmin, zmax = 0.5 * P0 / pz, 2.0 * P0 / pz

    def frame_fn(im, px):
        return fold_frame(im, px, zmin, zmax)

    img, ro = m._frame(inst, "frame A")
    fa = frame_fn(img, m._pixel(ro))
    t2, fa = sharpen.sharpen(inst, fa, frame_fn, tol)
    frames = [fa]
    if not sharpen.spent(t2):  # budget spent while tuning: answer from fa alone
        img, ro = m._frame(inst, "frame B")
        frames.append(frame_fn(img, m._pixel(ro)))
    good = [f for f in frames if f.get("ok")]
    if not good:
        return Result({}, 0.0, f"fold failed ({frames[0].get('why')})", debug={"frames": frames, "focus": foc,
                                                                                 "tuned": tuned + t2, "P0": P0})
    vals = [f["d_px"] * f["pixel"] for f in good]
    value = float(np.mean(vals))
    f0 = good[0]
    g.check("G4 sampling", f0["d_px"] >= 20)
    g.check("G5 blur", f0["sigma_px"] <= max(3.0, 2 * tol * f0["d_px"]))
    g.check("G6 A/B", len(vals) == 2 and abs(vals[0] - vals[1]) / value <= tol / 4)
    g.check("G3 square", abs(f0["ortho_err_deg"]) <= 1.5)
    g.check("G8 period", abs(f0["period_px"] * f0["pixel"] / P0 - 1) <= 0.01)
    g.check("G9 plausible", 0.05e-6 <= value <= 1.0e-6 and value < f0["period_px"] * f0["pixel"])
    trace.emit("measure", "pillar", params={"P0_nm": P0 * 1e9, "hfw_um": hfw * 1e6, "tuned": tuned + t2})
    why = (f"folded radial profile, rim-aware edge: d = {f0['d_px']:.1f} px, period {f0['period_px']:.1f} px, blur "
           f"{f0['sigma_px']:.1f} px; gates failed: {g.failed() or 'none'}")
    return Result({"value": value}, g.confidence, why, debug={"frames": frames, "focus": foc, "tuned": tuned + t2,
                                                              "gates": g.passed, "P0": P0})
