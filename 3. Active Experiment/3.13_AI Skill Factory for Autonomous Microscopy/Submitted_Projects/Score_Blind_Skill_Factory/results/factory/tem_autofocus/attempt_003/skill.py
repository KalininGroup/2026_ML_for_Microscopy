"""TEM autofocus by beam-tilt induced image shift (self-calibrating, 4-6 images).

Physics: tilting the illumination by an angle theta displaces the image of an object that is out of focus by
df * theta (parallax of the defocused plane). Two images taken at +theta and -theta are shifted against each other
by s = 2 * theta * df * w, where w (pixels per metre, with an unknown rotation and sign) is the deflector/camera
calibration. Even-order aberration terms (three-fold astigmatism ~ theta^2) cancel in the +/- difference.

Procedure:
1. a pair of images at +/-theta at the start focus f0 -> shift vector s0;
2. nominal guess of |df| (w ~ 1/pixel size) and a trial focus step f1 = f0 - guess;
3. a pair at f1 -> s1. The step f1 - f0 is known, so the response vector w = (s1 - s0)/(f1 - f0) is measured in
   situ (scale, rotation and sign); the defocus at f1 is s1.w/|w|^2 and focus goes to f2 = f1 - that;
4. if that last correction was large (the trial step went the wrong way), one more pair (Newton step).
Phase correlation (Hann window, sub-pixel upsampling) gives the shifts. If the view is empty (a hole), the stage is
stepped until the image has texture. Deflector and lens writes are skipped when the value is already set.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition
from skimage.registration import phase_cross_correlation

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging by the beam-tilt image-shift method "
                        "(+/- beam tilt pairs, response calibrated in situ by a known focus step).",
         "parameters": {"tilt_rad": 0.008, "size": 512, "exposure_s": 0.5, "redo_m": 200e-9}}


class _Scope:
    """Thin wrapper that remembers the last written tilt and focus to avoid redundant writes."""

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

    def set_tilt(self, tx, ty):
        if (tx, ty) != self.tilt:
            self.d.beam_tilt = Point(tx, ty)
            self.tilt = (tx, ty)

    def set_focus(self, z):
        z = float(z)
        if z != self.focus:
            self.f.defocus = z
            self.focus = z

    def grab(self):
        im = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, self.size, self.exposure)
        self.n += 1
        if self.px is None:
            try:
                self.px = float(im.metadata.binary_result.pixel_size.x)
            except Exception:
                self.px = None
        return np.asarray(im.data, dtype=float)


def _prep(a):
    a = a - a.mean()
    return a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def _textured(a):
    """Lag-1 autocorrelation: ~0 for shot noise in an empty hole, 0.2-0.5 on carbon film or particles."""
    a = a - a.mean()
    v = a.var()
    if not v > 0:
        return False
    r = ((a[:, :-1] * a[:, 1:]).mean() + (a[:-1] * a[1:]).mean()) / (2 * v)
    return r > 0.06


def _pair(sc, theta, first, need_texture=False, stage=None):
    """Images at +theta and -theta along x of the tilt frame; `first` (+1/-1) says which is taken first, so that
    consecutive pairs share a tilt setting. If need_texture, the first image is checked and the stage is stepped
    off an empty hole. Returns the shift of the +theta image against the -theta image."""
    ims = {}
    sc.set_tilt(sc.t0[0] + first * theta, sc.t0[1])
    ims[first] = sc.grab()
    if need_texture and stage is not None and not _textured(ims[first]):
        for dx, dy in [(0.8e-6, 0), (-1.6e-6, 0), (0.8e-6, 0.8e-6), (0, -1.6e-6), (1.2e-6, 0.8e-6)]:
            p = stage.position
            stage.absolute_move(StagePosition(x=p.x + dx, y=p.y + dy))
            ims[first] = sc.grab()
            if _textured(ims[first]):
                break
    sc.set_tilt(sc.t0[0] - first * theta, sc.t0[1])
    ims[-first] = sc.grab()
    sh, _, _ = phase_cross_correlation(_prep(ims[1]), _prep(ims[-1]), upsample_factor=40)
    return np.asarray(sh, dtype=float)


def run(microscope, tilt_rad=0.008, size=512, exposure_s=0.5, redo_m=200e-9):
    sc = _Scope(microscope, size, exposure_s)
    f0 = sc.focus
    best = f0
    trace = []
    first = 1
    try:
        s0 = _pair(sc, tilt_rad, first, True, microscope.specimen.stage)
        first = -first
        px = sc.px or 1e-9
        guess = np.hypot(*s0) * px / (2 * tilt_rad)
        step = -guess if guess > 50e-9 else -300e-9      # sign unknown here; the secant measures it
        f1 = f0 + step
        sc.set_focus(f1)
        s1 = _pair(sc, tilt_rad, first)
        first = -first
        w = (s1 - s0) / (f1 - f0)
        ww = float(w @ w)
        if not ww > 0:
            raise RuntimeError("no response to the focus step")
        df = float(s1 @ w) / ww
        trace.append({"s0": s0.round(2).tolist(), "s1": s1.round(2).tolist(), "step_nm": round(step * 1e9, 1),
                      "df1_nm": round(df * 1e9, 1)})
        cur, prev_s, prev_f = f1 - df, s1, f1
        best = cur
        sc.set_focus(cur)
        for _ in range(2):
            if abs(df) < redo_m:
                break
            s2 = _pair(sc, tilt_rad, first)
            first = -first
            w2 = (s2 - prev_s) / (cur - prev_f)
            if float(w2 @ w2) > 0.25 * ww:
                w, ww = w2, float(w2 @ w2)
            df = float(s2 @ w) / ww
            trace.append({"s": s2.round(2).tolist(), "df_nm": round(df * 1e9, 1)})
            prev_s, prev_f = s2, cur
            cur = cur - df
            best = cur
            sc.set_focus(cur)
    except Exception as e:
        trace.append({"error": repr(e)[:200]})
    finally:
        try:
            sc.set_tilt(*sc.t0)
        except Exception:
            pass
    try:
        sc.set_focus(best)
    except Exception:
        pass
    return {"defocus_m": float(best), "images": sc.n, "trace": trace}
