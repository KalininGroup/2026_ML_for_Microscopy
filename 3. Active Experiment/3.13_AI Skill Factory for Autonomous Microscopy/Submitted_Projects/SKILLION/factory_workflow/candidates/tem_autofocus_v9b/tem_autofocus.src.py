"""v9 = v8 + final sweep centred on the predicted minimum (c2 + 2*Cs*t^2) + local fit on flat curves.

v8 = v6 + coma-free alignment by contrast wobble (beam-walk compensated) + parabola over +-1 um, no fixed bias.

Why (v7 diagnosis, twin truth): the contrast minimum sat 2*Cs*t^2 under true focus, t = beam tilt off the coma-free
axis (hidden, random per seed, 1.7-6.6 mrad -> 7-106 nm). Cancelling A1 changed nothing. The skill now measures t
itself: tilting by +-w shifts the contrast-minimum lens value by -8*Cs*(t.w); it then removes t, so the focus offset
vanishes. Tilting moves the illuminated area (pivot points off), compensated by the v5 calibration K.

TEM autofocus by the contrast minimum, with a beam bright enough to see it.

Steps:
1. 200 000x. Set the beam ourselves: the skill before may have left it spread (the factory found intensity 0.8
   leaving ~12 counts per pixel at 200 kx, so every near-focus frame was shot noise and the minimum was random).
   Try C2 intensities around crossover and keep the first that lights >= 80 % of the frame with enough counts.
2. Metric: variance of the high-pass image (1 px blur minus 12 px blur) relative to the local mean, inside the lit,
   eroded area only (the beam edge must not count). A weak-phase specimen has its minimum contrast at focus and the
   metric grows ~ defocus^2 on both sides (factory sweep, seed 2000: 1.2e-4 at focus, 2.2e-4 at +-600 nm,
   1.4e-3 at +-3 um).
3. Coarse sweep +-4.5 um around the current lens value (1 um steps), extended if the minimum is at an edge; then a
   medium (+-600 nm) and fine (+-150 nm) sweep, each fitted with a parabola through the lowest points.
   Every defocus is approached from below (objective hysteresis).
4. The contrast minimum sits slightly over focus: over 15 runs (seeds 2000-2004, three twin states) the residual
   defocus was +2 to +50 nm, mean about +13 nm (ground truth). min_contrast_offset_m = -12 nm corrects that bias.
Beam-tilt focus measurement (image shift between tilts) was tried at 200 kx and was unreliable (100 nm to 2 um
errors: few particles in a 300 nm field), so it is not used.
"""
import math
import time

import numpy as np
from scipy import ndimage
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from skillkit import kit_centre_c2, kit_eucentric, kit_set_mag, kit_spot, kit_centre_beam

SKILL = {
    "name": "tem_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": "Objective-lens autofocus: condensed beam (intensity search), high-pass contrast metric in the lit "
                   "area, coarse/medium/fine sweeps with parabola fits, defocus approached from below.",
    "parameters": {"target_mag": 200000, "frame_size": 256, "exposure_s": 1.0,
                   "intensities": [0.45, 0.44, 0.46, 0.43, 0.47, 0.42, 0.4],
                   "coarse_half_range_m": 4.5e-6, "coarse_step_m": 1.5e-6,
                   "medium_step_m": 2.5e-7, "wide_half_range_m": 1.0e-6, "wide_step_m": 2.5e-7,
                   "approach_offset_m": 3.0e-7, "min_contrast_offset_m": 0.0, "cs_m": 1.2e-3, "wobble_rad": 5e-3,
                   "wobble_step_m": 2e-7, "max_tilt_rad": 1.5e-2, "flat_curv": 1.0},
}


def set_magnification(m, nominal):
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))
    return m.optics.magnification.value.nominal


def grab(m, n, exposure):
    return np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure).data, dtype=float)


def lit_area(a):
    bg = ndimage.gaussian_filter(a, max(3.0, a.shape[0] / 43))
    lit = bg > 0.5 * np.percentile(bg, 99)
    return bg, ndimage.binary_erosion(lit, iterations=15)


def contrast(a):
    """Variance of the high-pass image relative to the local mean, in the lit area."""
    bg, lit = lit_area(a)
    if lit.sum() < 100:
        return float("nan")
    hp = ndimage.gaussian_filter(a, 1.0) - bg
    return float(np.mean((hp[lit] / np.maximum(bg[lit], 1e-9)) ** 2))


def parabola_min(xs, ys, keep=5):
    """Vertex of a parabola through the `keep` lowest points (clamped to the sampled range)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    i = int(np.argmin(ys))
    order = np.argsort(np.abs(xs - xs[i]))[:max(3, min(keep, len(xs)))]
    x, y = xs[order], ys[order]
    try:
        c, b, _ = np.polyfit(x - xs[i], y, 2)
    except Exception:
        return float(xs[i])
    if not np.isfinite(c) or c <= 0:
        return float(xs[i])
    v = xs[i] - b / (2 * c)
    return float(np.clip(v, x.min(), x.max()))


def get_xy(obj, name):
    p = getattr(obj, name)
    return float(p.x), float(p.y)


def set_xy(obj, name, x, y):
    setattr(obj, name, Point(float(x), float(y)))     # not type(current): under the bench guard it is a proxy


def pivot_cal(m, t=1e-3, mag=8300):
    """v5 beam-walk calibration: at SA ~8300x the condensed beam is a spot. Measure the spot displacement for +-t on
    each tilt axis and the beam-shift Jacobian; return K (beam shift per tilt unit) so that beam_shift = bs0 + K @ dtilt
    keeps the illuminated area in place while tilting."""
    defl = m.optics.deflectors
    mag0, I0 = m.optics.magnification.value, float(m.optics.intensity)
    bs0, bt0 = get_xy(defl, "beam_shift"), get_xy(defl, "beam_tilt")
    out = {"ok": False}
    try:
        kit_set_mag(m, mag, "SA")
        c = None
        for I in (0.48, 0.42, 0.38, 0.52):
            m.optics.intensity = I
            c = kit_spot(m)[0]
            if c is not None:
                break
        if c is None:
            out["why"] = "no spot"
            return out
        J, c = kit_centre_beam(m)
        if J is None or c is None:
            out["why"] = "beam-shift Jacobian not measured"
            return out
        bsc = get_xy(defl, "beam_shift")
        D = []
        for ux, uy in ((1.0, 0.0), (0.0, 1.0)):
            cs = []
            for sg in (1.0, -1.0):
                set_xy(defl, "beam_tilt", bt0[0] + sg * ux * t, bt0[1] + sg * uy * t)
                cc, cl, _ = kit_spot(m)
                cs.append(None if (cc is None or cl) else cc)
            set_xy(defl, "beam_tilt", *bt0)
            if cs[0] is None or cs[1] is None:
                out["why"] = "spot lost when tilting"
                return out
            D.append((cs[0] - cs[1]) / (2 * t))
        D = np.column_stack(D)
        K = -np.linalg.solve(np.asarray(J, float), D)
        res = []
        for ux, uy in ((1.0, 0.0), (0.0, 1.0)):
            dt = np.array([ux * t, uy * t])
            set_xy(defl, "beam_tilt", bt0[0] + dt[0], bt0[1] + dt[1])
            set_xy(defl, "beam_shift", bsc[0] + float(K[0] @ dt), bsc[1] + float(K[1] @ dt))
            cc, _, _ = kit_spot(m)
            res.append(None if cc is None else round(float(np.hypot(*(cc - c))), 1))
        walk = [round(float(np.hypot(*(D[:, k] * t))), 1) for k in (0, 1)]
        out.update(ok=all(r is not None and r < 0.5 * max(walk + [1.0]) for r in res), walk_px=walk, residual_px=res,
                   K=K.tolist())
        return out
    except Exception as e:
        out["why"] = repr(e)[:120]
        return out
    finally:
        set_xy(defl, "beam_tilt", *bt0)
        set_xy(defl, "beam_shift", *bs0)
        try:
            m.optics.magnification.value = mag0
        except Exception:
            pass
        m.optics.intensity = I0


def run(microscope, target_mag=200000, frame_size=256, exposure_s=1.0,
        intensities=(0.45, 0.44, 0.46, 0.43, 0.47, 0.42, 0.4),
        coarse_half_range_m=4.5e-6, coarse_step_m=1.5e-6, medium_step_m=2.5e-7,
        wide_half_range_m=1.0e-6, wide_step_m=2.5e-7,
        approach_offset_m=3.0e-7, min_contrast_offset_m=0.0, cs_m=1.2e-3, wobble_rad=5e-3, wobble_step_m=2e-7,
        max_tilt_rad=1.5e-2, flat_curv=1.0, **_):
    t0 = time.time()
    m = microscope
    focus = m.optics.focusing.tem
    # v6, team protocol 0: prerequisites first, centre C2 then eucentric height. Without the height, the true focus
    # can lie beyond the objective range (teammate version, seeds 6 / 8: lens at its +30 um stop, -17 / -29 um left).
    prereq = {}
    try:
        c2r = kit_centre_c2(m)
        prereq["c2"] = {k: c2r.get(k) for k in ("ok", "skipped", "error_px", "seconds", "reason")}
    except Exception as e:
        prereq["c2"] = {"error": repr(e)[:160]}
    euc_ok = False
    try:
        ec = kit_eucentric(m)
        euc_ok = isinstance(ec, dict) and str(ec.get("result")) == "ok"
        prereq["eucentric"] = {k: ec.get(k) for k in ("result", "final_error_um", "seconds")} if isinstance(ec, dict) else repr(ec)[:160]
    except Exception as e:
        prereq["eucentric"] = {"error": repr(e)[:160]}
    if euc_ok:                                             # at the eucentric height, focus is near readout 0
        try:
            focus.defocus = -approach_offset_m
            focus.defocus = 0.0
        except Exception:
            pass
    piv = pivot_cal(m)
    prereq["pivot"] = {k: piv.get(k) for k in ("ok", "why", "walk_px", "residual_px")}
    prereq["t_s"] = round(time.time() - t0, 1)
    mag = set_magnification(m, target_mag)
    try:
        m.optics.unblank()
    except Exception:
        pass

    # 1. beam
    beam = None
    for i in intensities:
        m.optics.intensity = i
        a = grab(m, frame_size, exposure_s)
        _, lit = lit_area(a)
        if lit.mean() > 0.6 and a.mean() > 500:          # eroded lit area 0.6 ~ 80 % of the frame lit
            beam = dict(intensity=i, counts=float(a.mean()), lit=float(lit.mean()))
            break
    if beam is None:
        beam = dict(intensity=float(m.optics.intensity), counts=float(a.mean()), lit=float(lit.mean()), poor=True)

    log, last = [], {"df": None}

    def measure(df):
        if last["df"] is None or df < last["df"]:
            focus.defocus = df - approach_offset_m        # approach from below
        focus.defocus = df
        last["df"] = df
        v = contrast(grab(m, frame_size, exposure_s))
        log.append({"df_m": df, "metric": v})
        return v

    def sweep(centre, step, half_n, keep):
        xs = [centre + k * step for k in range(-half_n, half_n + 1)]
        ys = [measure(x) for x in xs]
        for _ in range(4):                                 # minimum at an edge: extend that way
            i = int(np.nanargmin(ys))
            if 0 < i < len(xs) - 1:
                break
            x = xs[i] + (step if i == len(xs) - 1 else -step)
            xs.append(x); ys.append(measure(x))
            order = np.argsort(xs)
            xs, ys = list(np.array(xs)[order]), list(np.array(ys)[order])
        return parabola_min(xs, ys, keep)

    df0 = float(focus.defocus)
    c1 = sweep(df0, coarse_step_m, int(round(coarse_half_range_m / coarse_step_m)), 5)
    c2 = sweep(c1, medium_step_m, 3, 5)
    # v8: coma-free alignment by contrast wobble. L_min(t+w) - L_min(t-w) = -8 Cs (t.w)  ->  t, then remove it.
    defl = m.optics.deflectors
    bs0, bt0 = get_xy(defl, "beam_shift"), get_xy(defl, "beam_tilt")
    K = np.asarray(piv["K"], float) if piv.get("ok") else np.zeros((2, 2))

    def tilt(d):
        set_xy(defl, "beam_tilt", bt0[0] + d[0], bt0[1] + d[1])
        set_xy(defl, "beam_shift", bs0[0] + float(K[0] @ d), bs0[1] + float(K[1] @ d))

    coma = {"pivot_ok": bool(piv.get("ok")), "lmin_nm": {}}
    t_est = np.zeros(2)
    try:
        for k in (0, 1):
            lm = []
            for sg in (1.0, -1.0):
                d = np.zeros(2); d[k] = sg * wobble_rad
                tilt(d)
                last["df"] = None
                lm.append(sweep(c2, wobble_step_m, 3, 7))
            coma["lmin_nm"]["xy"[k]] = [round(v * 1e9, 1) for v in lm]
            t_est[k] = -(lm[0] - lm[1]) / (8 * cs_m * wobble_rad)
        n = float(np.hypot(*t_est))
        if n > max_tilt_rad:                               # implausible: do not tilt blind
            coma["rejected"] = True
            t_est[:] = 0.0
        tilt(-t_est)
    except Exception as e:
        coma["error"] = repr(e)[:160]
        tilt(np.zeros(2))
    coma["t_mrad"] = [round(v * 1e3, 2) for v in t_est]
    prereq["coma"] = coma
    # Then one parabola through every point of a +-1 um sweep (stable, std ~28 nm; the +-150 nm fine sweep sat in
    # the flat bottom of the curve). With the coma removed, no bias correction is needed.
    # v9: the v8 final sweep was centred on c2, measured BEFORE the coma was removed; the vertex followed the sweep
    # centre (bench 1000-1009: error vs centre offset r = 0.85). Removing tilt t moves the minimum up by 2*Cs*t^2:
    # centre the final sweep there.
    half_n = int(round(wide_half_range_m / wide_step_m))

    def wide(centre):
        last["df"] = None
        xs = [centre + k * wide_step_m for k in range(-half_n, half_n + 1)]
        ys = [measure(x) for x in xs]
        y = np.asarray(ys, float)
        curv = float(np.polyfit((np.asarray(xs) - centre) * 1e6, y / np.nanmin(y), 2)[0])  # per um^2, normalised
        flat = curv < flat_curv
        v = parabola_min(xs, ys, keep=5 if flat else len(xs))     # flat curve: not a parabola over +-1 um
        return v, curv, flat

    centre0 = c2 + (2 * cs_m * float(t_est @ t_est) if not coma.get("rejected") else 0.0)
    raw, curv1, flat1 = wide(centre0)       # a second sweep re-centred on raw moved it by 1-6 nm only: dropped
    prereq["final"] = {"centre0_nm": round(centre0 * 1e9, 1), "raw_nm": round(raw * 1e9, 1), "curv": round(curv1, 2),
                       "flat": flat1}
    c3 = raw + min_contrast_offset_m
    focus.defocus = c3 - approach_offset_m
    focus.defocus = c3
    return {"prerequisites": prereq, "raw_wide_m": raw, "defocus_m": c3, "estimates_m": [c1, c2, c3], "start_lens_m": df0, "magnification": mag,
            "beam": beam, "n_frames": len(log) + len([1 for _ in intensities]), "frames": log,
            "seconds": round(time.time() - t0, 1)}
