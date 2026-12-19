"""TEM autofocus by beam-tilt induced image shift (self-calibrating, usually 4 images).

Physics: tilting the illumination by theta displaces the image of a defocused object by df * theta (parallax), so
images at +theta and -theta are shifted by s = 2 * theta * df * w, where w (pixels per metre, unknown rotation and
sign) is the deflector/camera calibration. Even-order aberrations cancel in the +/- difference; the remaining odd
terms (Cs theta^3) add only a few nm. A small tilt keeps the shift inside the field at micrometre defocus, a large
tilt gives fine resolution (several pixels per 50 nm) near focus.

Procedure (deflector and lens writes cost ~1 s each on the twin, images 4-8 s, so both are kept few):
1. coarse pair A (tilt as found) and B (-t1) at the start focus f0 -> s0 = w t1 df0, |df0| ~ |s0| pixel / t1;
2. trial step to f1 = f0 -/+ |df0|. The direction is guessed from the skewness of the smoothed image (particles
   look dark-dominated under focus, bright-dominated over focus). First fine image C(-t2) at f1: its shift
   against B is w (t1 df0 - t2 df1) = s0 if f1 is at focus, s0 (t1 - 2 t2)/t1 if the step went the wrong way
   (df1 = 2 df0). This verifies the guess without an extra image (low-pass correlation, as the focus differs);
3. towards focus: D(+t2) completes the symmetric fine pair at f1 (4 images in all). Away: a fine pair on the
   other side of f0 (5 images). If the cross check is inconclusive, D is taken anyway and accepted if its
   shift is small. The known focus step between the coarse and the fine pair calibrates w in situ (secant on
   s / tilt difference); the fine pair gives the remaining defocus, and a Newton step with a fresh fine pair
   follows only if that correction is still large. With t1 = t2 the image C needs no deflector write and the
   wrong-way case shows up as c = -s0 (same size, opposite sign), so 4 images and 5 writes suffice. The fine pair must be symmetric: unequal tilts are biased by
   the even-order tilt terms (~3 px at -8/+25 mrad); for the coarse pair that bias only perturbs the
   calibration of w by a few per cent, which hardly matters for the small final correction.
If the field is dark or unevenly lit (the beam is off the field, or the beam tilt moves it off: condenser
aperture, beam shift or pivot points misaligned), the beam is spread until the field is evenly lit and the focus
is found from the contrast minimum, then refined with a smaller beam tilt that keeps the field lit (about 10 images; a contrast scan if that does not converge); a well-aligned column keeps the 4-image path.
An empty view (a hole: the two coarse images do not correlate) makes the stage step 1.5 um onto the film; the
stage goes back to the start position at the end.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging by the beam-tilt image-shift method: coarse and "
                        "fine +/- beam-tilt pairs, response calibrated in situ by a known focus step.",
         "parameters": {"tilt_coarse_rad": 0.015, "tilt_fine_rad": 0.015, "size": 512, "exposure_s": 0.5,
                        "redo_m": 200e-9, "skew_hint": 1.5}}


class _Scope:
    """Remembers the last written tilt and focus to skip redundant writes; counts images."""

    def __init__(self, m, size, exposure):
        self.m, self.size, self.exposure = m, size, exposure
        self.d = m.optics.deflectors
        self.f = m.optics.focusing.tem
        try:
            t = self.d.beam_tilt
            self.t0 = (float(t.x), float(t.y))
        except Exception:
            self.t0 = (0.0, 0.0)
        self.tilt = self.t0
        self.focus = float(self.f.defocus)
        self.px = None
        self.n = 0

    def set_tilt(self, theta):
        t = (self.t0[0] + theta, self.t0[1])
        if t != self.tilt:
            self.d.beam_tilt = Point(t[0], t[1])
            self.tilt = t

    def set_focus(self, z):
        z = float(z)
        if z != self.focus:
            self.f.defocus = z
            self.focus = z

    def grab(self, theta):
        self.set_tilt(theta)
        im = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, self.size, self.exposure)
        self.n += 1
        if self.px is None:
            try:
                self.px = float(im.metadata.binary_result.pixel_size.x)
            except Exception:
                self.px = None
        return np.asarray(im.data, dtype=float)


def _win(a):
    a = a - a.mean()
    return a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def _shift(ref, mov):
    """Position of the features in `ref` minus their position in `mov` (pixels, row/col)."""
    sh, _, _ = phase_cross_correlation(_win(ref), _win(mov), upsample_factor=40)
    return np.asarray(sh, dtype=float)


def _shift_lowpass(ref, mov):
    """Shift between images at very different focus: compare only the low-frequency (mass/amplitude) contrast."""
    r, m = ndi.gaussian_filter(ref, 2.5), ndi.gaussian_filter(mov, 2.5)
    sh, _, _ = phase_cross_correlation(_win(r), _win(m), upsample_factor=4, normalization=None)
    return np.asarray(sh, dtype=float)


def _match(ref, mov, sh):
    """Correlation coefficient of the two images after removing the measured shift (overlap region only), on
    smoothed images: the fine phase-contrast texture changes with the tilt near focus (correlation of raw images
    falls to ~0 at -0.7 um defocus on film), the coarse structure does not. Shot noise in an empty hole gives
    |r| < ~0.05 (independent noise, ~2000 independent smoothed cells), film or particles 0.1-0.9."""
    dy, dx = int(round(sh[0])), int(round(sh[1]))
    h, w = ref.shape
    if abs(dy) > h // 2 or abs(dx) > w // 2:
        return 0.0
    r = ref[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
    m = mov[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    r, m = ndi.gaussian_filter(r, 3.0), ndi.gaussian_filter(m, 3.0)
    r, m = r - r.mean(), m - m.mean()
    den = float(np.sqrt((r * r).sum() * (m * m).sum()))
    return float((r * m).sum()) / den if den > 0 else 0.0


def _skew(a):
    a = a - a.mean()
    v = float((a * a).mean())
    return float((a ** 3).mean()) / v ** 1.5 if v > 0 else 0.0


class _Illum(Exception):
    """The field of view is not evenly lit (beam off the field, or moved off by the beam tilt)."""


def _lit(a, floor=50.0):
    """Evenly lit field: mean well above the dark level (~3 counts) and no illumination edge across the field."""
    if not float(a.mean()) > floor:
        return False
    h, w = (a.shape[0] // 4) * 4, (a.shape[1] // 4) * 4
    b = a[:h, :w].reshape(4, h // 4, 4, w // 4).mean(axis=(1, 3))
    return float(b.min()) > 0.7 * float(b.max())


def _flat(a):
    """Divide out the slowly varying illumination (the spread, tilted beam lights the field unevenly), so that the
    correlation follows the specimen and not the illumination edge."""
    return a / np.maximum(ndi.gaussian_filter(a, 24.0), 1e-6)


def _rescue(sc, m, trace, f0):
    """Recovery when the beam does not light the field evenly (condenser aperture, beam shift and pivot points
    misaligned by an earlier procedure). 1) Spread the beam (condenser C2 away from crossover) until the field is
    evenly lit, also with a small beam tilt (the misaligned pivot points move the beam with the tilt; 8, 5 or
    3 mrad are tried), and lengthen the exposure for the weaker beam. 2) The image shift between +t and -t tilt
    is proportional to the defocus: one known 0.4 um focus step calibrates the slope in situ for a rough estimate,
    then tilt pairs 0.5 um either side of it give the zero crossing (pairs at focus itself are noisy, the thin
    film has almost no contrast there); about 10 images. 3) Only if that does not converge: rough focus from the image contrast without tilt (a thin
    film shows the least contrast near Gaussian focus; the minimum sits some tens of nm underfocus because
    spherical aberration adds phase), then the same bracketing, or a finer contrast scan if no tilt
    keeps the field lit. The intensity and tilt are set back at the end."""
    sc.set_tilt(0.0)
    opt = m.optics
    i0 = float(opt.intensity)
    found, first, t = None, None, None
    try:
        # spread the beam step by step; keep the first setting where the field and both tilted images are lit
        for d_i in (-0.05, -0.1, -0.15, -0.2, -0.3, 0.15, 0.25):
            i = min(max(i0 + d_i, 0.0), 1.0)
            opt.intensity = i
            sc.set_tilt(0.0)
            a = sc.grab(0.0)
            ok = _lit(a)
            rec = {"intensity": round(i, 3), "mean": round(float(a.mean()), 1), "lit": ok}
            trace.append(rec)
            if not ok:
                continue
            if first is None:
                first = (i, a)
            for tt in (0.008, 0.005, 0.003):
                p_, q_ = sc.grab(+tt), sc.grab(-tt)
                if _lit(p_) and _lit(q_) and 0.5 < float(p_.mean()) / float(q_.mean()) < 2.0:
                    t, p_first = tt, _shift(_flat(p_), _flat(q_))
                    break
            rec["tilt_rad"] = t
            if t is not None:
                found = a
                break
        if found is None and first is not None:
            opt.intensity = first[0]
            found = first[1]
        if found is None:
            return f0
        sc.set_tilt(0.0)
        sc.exposure = float(np.clip(sc.exposure * 3000.0 / max(float(found.mean()), 1.0), sc.exposure, 4.0))

        def pair(z):
            sc.set_focus(z)
            a, b = sc.grab(+t), sc.grab(-t)
            if not (_lit(a) and _lit(b)):
                raise _Illum()
            return _shift(_flat(a), _flat(b))

        def bracket(z, h):
            """Tilt pairs at z-h and z+h, both away from focus where the image has contrast to correlate (at focus
            a thin film nearly vanishes and the shift is noisy); the shift is linear in defocus, so the zero
            crossing between them is the focus."""
            sa, sb = pair(z - h), pair(z + h)
            d = sb - sa
            if float(d @ d) <= 0:
                return None
            return z - h - float(sa @ d) / float(d @ d) * 2 * h

        if t is not None:
            try:
                dz = 0.4e-6                                  # rough: start focus and a known step
                pb = pair(f0 + dz)
                w = (pb - p_first) / dz
                # parallax: the +/-t pair moves by 2 t df / pixel; a slope far from that means a failed correlation
                ratio = (np.sqrt(float(w @ w)) * sc.px / (2 * t)) if sc.px else 1.0
                trace.append({"slope_ratio": round(float(ratio), 2)})
                if 0.5 < ratio < 2.0:
                    z = f0 - float(p_first @ w) / float(w @ w)
                    trace.append({"slope_px_per_um": np.round(w * 1e-6, 2).tolist(), "z_nm": round((z - f0) * 1e9, 1)})
                    for _ in range(2):
                        if abs(z - f0) > 4e-6:
                            break
                        zn = bracket(z, 0.5e-6)
                        if zn is None:
                            break
                        trace.append({"bracket_nm": round((zn - f0) * 1e9, 1)})
                        done = abs(zn - z) < 0.2e-6
                        z = zn
                        if done:
                            return z
                    if "bracket_nm" in trace[-1] and abs(z - f0) <= 4e-6:
                        return z
            except _Illum:
                pass
            trace.append({"direct": "not converged, contrast scan"})

        def contrast(z):
            sc.set_focus(z)
            c = sc.grab(0.0)[64:-64, 64:-64]
            return float(c.std() / max(c.mean(), 1e-9))

        zs = f0 + 1.0e-6 * (np.arange(7) - 3.0)            # covers +/-3 um
        cs = np.array([contrast(z) for z in zs])
        k = int(np.clip(np.argmin(cs), 1, 5))
        c2, c1, _ = np.polyfit([-1.0, 0.0, 1.0], cs[k - 1:k + 2], 2)
        v = -c1 / (2 * c2) if c2 > 0 else 0.0
        z0 = float(zs[k] + np.clip(v, -1.0, 1.0) * 1.0e-6)
        trace.append({"contrast_min_nm": round((z0 - f0) * 1e9, 1)})
        if t is None:                                        # no usable tilt: refine by contrast alone
            centre = z0
            for step in (0.25e-6, 0.1e-6):
                zz = centre + step * (np.arange(5) - 2.0)
                cc = np.array([contrast(z) for z in zz])
                centre = float(zz[int(np.argmin(cc))])
                q2, q1, _ = np.polyfit(np.arange(5) - 2.0, cc, 2)
                if q2 > 0 and abs(-q1 / (2 * q2)) <= 2.5:
                    centre = float(zz[2] + (-q1 / (2 * q2)) * step)
            trace.append({"contrast_refined_nm": round((centre - f0) * 1e9, 1)})
            return centre

        z = z0
        for _ in range(2):
            zn = bracket(z, 0.5e-6)
            if zn is None or abs(zn - z0) > 1.0e-6:
                return z
            trace.append({"bracket_nm": round((zn - f0) * 1e9, 1)})
            done = abs(zn - z) < 0.2e-6
            z = zn
            if done:
                break
        return z
    except Exception as e:
        trace.append({"error": repr(e)[:200]})
        return f0 if found is None else sc.focus
    finally:
        sc.set_tilt(0.0)
        opt.intensity = i0


def _coarse_pair(sc, t1, stage, trace):
    """Coarse pair A (tilt as found, no deflector write), B(-t1). If the two images do not match (empty view: a
    hole of the holey film, ~1.2 um across), step the stage by 1.5 um (beyond the hole edge from anywhere in the
    hole) in turn to +x, -x, +y, -y until the view shows film or particles. Returns the stage offset used."""
    offsets = [(0.0, 0.0), (1.5e-6, 0.0), (-1.5e-6, 0.0), (0.0, 1.5e-6), (0.0, -1.5e-6), (1.5e-6, 1.5e-6),
               (-1.5e-6, -1.5e-6)]
    p0 = None
    for k, (ox, oy) in enumerate(offsets):
        if k > 0:
            if stage is None:
                break
            if p0 is None:
                p = stage.position
                p0 = (float(p.x), float(p.y))
            stage.absolute_move(StagePosition(x=p0[0] + ox, y=p0[1] + oy))
        A = sc.grab(0.0)
        if not _lit(A):
            raise _Illum()
        B = sc.grab(-t1)
        if not _lit(B) or not 0.5 < float(B.mean()) / float(A.mean()) < 2.0:
            raise _Illum()
        s0 = _shift(A, B)
        q = _match(A, B, s0)
        trace.append({"match": round(q, 3)})
        if q > 0.08:
            break
    return A, B, s0, p0


def run(microscope, tilt_coarse_rad=0.015, tilt_fine_rad=0.015, size=512, exposure_s=0.5, redo_m=200e-9,
        skew_hint=1.5):
    t1, t2 = float(tilt_coarse_rad), float(tilt_fine_rad)
    sc = _Scope(microscope, size, exposure_s)
    f0 = sc.focus
    best = f0
    trace = []
    p0, stage = None, None
    try:
        try:
            stage = microscope.specimen.stage
        except Exception:
            stage = None
        A, B, s0, p0 = _coarse_pair(sc, t1, stage, trace)
        g0 = s0 / t1                                     # = w * df0  (pixels per rad)
        px = sc.px or 1e-9
        mag = max(float(np.hypot(*s0)) * px / t1, 30e-9)
        # Which side of focus? Hint from the image itself: under focus the (smoothed) image of particles is
        # dominated by dark blobs (negative skewness), over focus by bright ones. Only a hint for the direction
        # of the trial step; the cross check below verifies it, so a wrong or missing hint costs one image.
        k = _skew(ndi.gaussian_filter(0.5 * (A + B), 2.0))
        sgn = 1.0 if k < -skew_hint else -1.0          # +1: step up (start was under focus)
        f1 = f0 + sgn * mag
        sc.set_focus(f1)
        C = sc.grab(-t2)                                 # first image of the fine pair at f1
        if not _lit(C):
            raise _Illum()
        # shift of C against B: w (t1 df0 - t2 df1) = s0 if f1 is at focus, s0 (t1 - 2 t2) / t1 if the trial
        # step went the wrong way (df1 = 2 df0). Low-pass correlation: the two images differ in focus.
        c = _shift_lowpass(C, B)
        c_in, c_out = s0, s0 * (t1 - 2 * t2) / t1
        e_in, e_out = float(np.hypot(*(c - c_in))), float(np.hypot(*(c - c_out)))
        side = 0
        if float(np.hypot(*s0)) > 4:
            if e_in < 0.25 * float(np.hypot(*c_in)) + 2 and e_in < e_out:
                side = 1
            elif e_out < 0.2 * float(np.hypot(*c_out)) + 2 and e_out < e_in:
                side = -1
        trace.append({"skew": round(k, 2), "s0": s0.round(2).tolist(), "cross": c.round(2).tolist(), "side": side})
        ff, s1 = None, None
        if side >= 0:
            D = sc.grab(+t2)
            if not _lit(D):
                raise _Illum()
            s1 = _shift(D, C)
            # plausible only if f1 is near focus (|df1| < 400 nm by the nominal scale)
            if side == 0 and float(np.hypot(*s1)) * px / (2 * t2) > 400e-9:
                s1 = None
            else:
                ff = f1
            trace.append({"fine_at_f1": None if s1 is None else s1.round(2).tolist()})
        if ff is None:                                   # the trial step went away from focus
            ff = f0 - sgn * mag
            sc.set_focus(ff)
            D = sc.grab(sc.tilt[0] - sc.t0[0])           # keep the current tilt for the first image
            E = sc.grab(-(sc.tilt[0] - sc.t0[0]))
            s1 = _shift(E, D) * (1 if sc.tilt[0] > sc.t0[0] else -1)
        g1 = s1 / (2 * t2)
        # secant calibration of w from the coarse and fine pair (both normalised to s / 2t = w * df)
        w = (g1 - g0) / (ff - f0)
        ww = float(w @ w)
        if not ww > 0:
            raise RuntimeError("no response to the focus step")
        df = float(g1 @ w) / ww
        trace.append({"s_fine": s1.round(2).tolist(), "df_nm": round(df * 1e9, 1)})
        cur = ff - df
        best = cur
        sc.set_focus(cur)
        prev_g, prev_f = g1, ff
        sgn = 1 if sc.tilt[0] > sc.t0[0] else -1
        for _ in range(3):
            if abs(df) < redo_m:
                break
            P = sc.grab(sgn * t2)
            Q = sc.grab(-sgn * t2)
            s = _shift(P, Q) * sgn
            g = s / (2 * t2)
            if abs(cur - prev_f) > 30e-9:
                w2 = (g - prev_g) / (cur - prev_f)
                if 0.25 * ww < float(w2 @ w2) < 4 * ww:
                    w, ww = w2, float(w2 @ w2)
            df = float(g @ w) / ww
            trace.append({"s": s.round(2).tolist(), "df_nm": round(df * 1e9, 1)})
            prev_g, prev_f = g, cur
            cur = cur - df
            best = cur
            sc.set_focus(cur)
            sgn = -sgn
    except _Illum:
        trace.append({"illumination": "not evenly lit: spread the beam, contrast-minimum focus"})
        try:
            best = _rescue(sc, microscope, trace, f0)
        except Exception as e:
            trace.append({"error": repr(e)[:200]})
    except Exception as e:
        trace.append({"error": repr(e)[:200]})
    finally:
        try:
            sc.set_tilt(0.0)
        except Exception:
            pass
    try:
        sc.set_focus(best)
    except Exception:
        pass
    if p0 is not None:                                   # the view was moved off a hole: go back
        try:
            stage.absolute_move(StagePosition(x=p0[0], y=p0[1]))
        except Exception:
            pass
    return {"defocus_m": float(best), "images": sc.n, "trace": trace}
