"""TEM autofocus by beam-tilt induced image shift (self-calibrating, 4-6 images).

Physics: tilting the illumination by an angle theta displaces the image of an object that is out of focus by
df * theta (geometric parallax of the defocused plane). Two images taken at +theta and -theta are shifted against
each other by s = 2 * theta * df * K, where K (pixels per metre, with an unknown rotation/sign) is the deflector
calibration. Even-order aberration terms (e.g. three-fold astigmatism ~ theta^2) cancel in the +/- difference.

Procedure:
1. pair of images at +/-theta at the start focus f0 -> shift vector s0;
2. nominal guess of the defocus (K ~ 1/pixel size) and a trial focus step to f1 = f0 - guess;
3. pair at f1 -> s1. The step f1 - f0 is known, so the response vector v = (s1 - s0)/(f1 - f0) is measured
   in-situ (scale, rotation and sign); the defocus at f1 is s1.v/|v|^2 and focus goes to f2 = f1 - that;
4. if the predicted correction was still large, one more pair at f2 (Newton step with the measured v).
Phase correlation (Hann window, sub-pixel upsampling) gives the shifts. If the view is empty (hole), the stage is
stepped until the image has texture.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition
from skimage.registration import phase_cross_correlation

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging by the beam-tilt image-shift method "
                        "(+/- beam tilt pairs, in-situ calibrated response).",
         "parameters": {"tilt_rad": 0.008, "size": 512, "exposure_s": 0.5, "tol_m": 15e-9}}


def _grab(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure)
    a = np.asarray(im.data, dtype=float)
    try:
        px = float(im.metadata.binary_result.pixel_size.x)
    except Exception:
        px = None
    return a, px


def _prep(a):
    a = a - a.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return a * w


_ORDER = [1]


def _pair(m, t0, u, theta, size, exposure):
    """Images at +theta and -theta (order alternates to save one deflector change); returns shift(+ vs -)."""
    d = m.optics.deflectors
    ims = {}
    px = None
    for sgn in (_ORDER[0], -_ORDER[0]):
        d.beam_tilt = Point(t0[0] + sgn * theta * u[0], t0[1] + sgn * theta * u[1])
        ims[sgn], p = _grab(m, size, exposure)
        px = px or p
    _ORDER[0] = -_ORDER[0]
    sh, err, _ = phase_cross_correlation(_prep(ims[1]), _prep(ims[-1]), upsample_factor=40)
    return np.asarray(sh, dtype=float), px, ims[1]


def _textured(a):
    return a.std() / max(abs(a.mean()), 1e-9) > 0.01


def run(microscope, tilt_rad=0.008, size=512, exposure_s=0.5, tol_m=15e-9):
    m = microscope
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    try:
        t = d.beam_tilt
        t0 = (float(t.x), float(t.y))
    except Exception:
        t0 = (0.0, 0.0)
    u = (1.0, 0.0)
    f0 = float(f.defocus)
    best = f0
    try:
        _ORDER[0] = 1
        s0, px, a = _pair(m, t0, u, tilt_rad, size, exposure_s)
        if not _textured(a):          # empty view (hole): step the stage until the image has texture
            for dx, dy in [(1e-6, 0), (-2e-6, 0), (1e-6, 1e-6), (0, -2e-6)]:
                p = m.specimen.stage.position
                m.specimen.stage.absolute_move(StagePosition(x=p.x + dx, y=p.y + dy))
                s0, px, a = _pair(m, t0, u, tilt_rad, size, exposure_s)
                if _textured(a):
                    break
        px = px or 1e-9
        guess = np.hypot(*s0) * px / (2 * tilt_rad)
        step = -guess if guess > 50e-9 else -300e-9      # sign convention guessed; corrected by the secant
        f1 = f0 + step
        f.defocus = f1
        s1, _, _ = _pair(m, t0, u, tilt_rad, size, exposure_s)
        v = (s1 - s0) / (f1 - f0)
        vv = float(v @ v)
        if vv <= 0:
            raise RuntimeError("no response")
        df1 = float(s1 @ v) / vv
        f2 = f1 - df1
        best = f2
        f.defocus = f2
        cur, prev_s, prev_f = f2, s1, f1
        for _ in range(2):
            if abs(df1) < 200e-9:
                break
            s2, _, _ = _pair(m, t0, u, tilt_rad, size, exposure_s)
            v2 = (s2 - prev_s) / (cur - prev_f)
            if float(v2 @ v2) > 0.25 * vv:
                v, vv = v2, float(v2 @ v2)
            df1 = float(s2 @ v) / vv
            prev_s, prev_f = s2, cur
            cur = cur - df1
            best = cur
            f.defocus = cur
    except Exception:
        pass
    finally:
        try:
            d.beam_tilt = Point(t0[0], t0[1])
        except Exception:
            pass
    try:
        f.defocus = best
    except Exception:
        pass
    return {"defocus_m": float(best)}
