"""TEM autofocus by beam-tilt image displacement (6 short exposures, signed, self-calibrated).

Physics: tilting the illumination by +t and -t displaces the image of an object that is dz away from the Gaussian
image plane by about 2*t*dz in opposite directions; at exact focus the displacement vanishes and its sign tells on
which side the objective is. Hence the displacement between the +t and -t images is linear in the objective
setting z:  s(z) = k * (z - z_focus)  (spherical aberration, astigmatism and misalignment only add small offsets
and a little curvature close to focus). The factor k (pixel size x tilt calibration) is measured from the images.

Procedure
 1. Pair at the current setting z_a (one image at +t, one at -t) -> displacement s_a (sub-pixel cross correlation
    of band-passed, windowed images).
 2. Pair at z_a + 1 um -> s_b;  k = (s_b - s_a) / 1 um  (2-D vector, uses both image axes). The tilt is small enough
    that even a 4 um defocus moves the image by only ~20 % of the field (larger shifts break the correlation).
 3. z1 = z_a - (s_a . k) / (k . k)   (linear extrapolation to the zero of the displacement).
 4. Pair at z1 -> small residual s_c; the local slope (secant to the nearest earlier pair) removes what is left
    (curvature of s(z)). If the residual is not small yet, or the geometry is inconsistent (displacements not along
    k = no usable features), the step is repeated (<= 3 times).
 5. Featureless field: step the stage once and redo 1-4; last resort: contrast-minimum search (a thin specimen shows
    the least contrast at focus).
The beam is returned to the untilted position.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens in TEM imaging from the displacement between beam-tilted images.",
         "parameters": {}}

TILT = 0.008          # beam tilt (+-), unitless deflector units
DZ_CAL = 1.0e-6       # objective step used to measure the displacement slope (m)
SIZE = 512            # camera pixels
EXPOSURE = 0.1        # s
TOL_NM = 200.0        # residual displacement (expressed as focus error) below which the linear model is trusted
MIN_SHIFT_PX = 8.0    # displacement change over DZ_CAL needed to call the measurement "a signal"


class _Rig:
    def __init__(self, m):
        self.m = m
        self.f = m.optics.focusing.tem
        self.defl = m.optics.deflectors
        self.sign = 0                                      # current tilt sign (0 = untilted)
        self.n = 0

    def grab(self, sign):
        if sign != self.sign:
            self.defl.beam_tilt = (sign * TILT, 0.0)
            self.sign = sign
        self.n += 1
        im = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, SIZE, EXPOSURE).data.astype(float)
        n = im.shape[0]
        im = ndi.gaussian_filter(im, 1.0) - ndi.gaussian_filter(im, 8)    # band-pass: no gradient, less shot noise
        w = np.hanning(n)
        return im * np.outer(w, w)

    def pair(self, z):
        """Displacement (row, col px) of the -tilt image relative to the +tilt image at objective setting z."""
        self.f.defocus = float(z)
        first = self.sign if self.sign else 1                     # start with the tilt we are already at
        a = self.grab(first)
        b = self.grab(-first)
        plus, minus = (a, b) if first > 0 else (b, a)
        s, _, _ = phase_cross_correlation(plus, minus, upsample_factor=20, normalization=None)
        return np.asarray(s, float)

    def straight(self):
        if self.sign:
            self.defl.beam_tilt = (0.0, 0.0)
            self.sign = 0


def _aligned(s, k):
    """True when displacement s lies along the slope direction k (a random match would not)."""
    ns, nk = np.linalg.norm(s), np.linalg.norm(k)
    if ns < MIN_SHIFT_PX or nk == 0:                            # too small to judge the direction
        return True
    return abs(s[0] * k[1] - s[1] * k[0]) / (ns * nk) < 0.15


def _tilt_focus(rig, z_a):
    """Return the focus setting from beam-tilt displacements, or None when the measurement is not trustworthy."""
    s_a = rig.pair(z_a)
    s_b = rig.pair(z_a + DZ_CAL)
    k = (s_b - s_a) / DZ_CAL                                    # px per metre of objective setting
    kk = float(k @ k)
    if np.sqrt(kk) * DZ_CAL < MIN_SHIFT_PX or not (_aligned(s_a, k) and _aligned(s_b, k)):
        return None
    pts = [(z_a, s_a), (z_a + DZ_CAL, s_b)]
    z = z_a - float(s_a @ k) / kk
    for _ in range(3):
        s = rig.pair(z)
        zn, sn = min(pts, key=lambda p: abs(p[0] - z))          # nearest earlier pair -> local slope
        pts.append((z, s))
        k2 = (sn - s) / (zn - z) if abs(zn - z) > 30e-9 else k
        ratio = float(k2 @ k) / kk
        if not (0.6 < ratio < 1.6) or not _aligned(k2, k):      # a noisy secant: keep the calibrated slope
            k2 = k
        corr = float(s @ k2) / float(k2 @ k2)
        z -= corr
        if np.linalg.norm(s) / np.sqrt(kk) < TOL_NM * 1e-9 and _aligned(s, k):
            return z                                            # residual was small: the correction is reliable
    return None


def _contrast_search(rig, centre, span=4e-6, steps=9, rounds=3):
    m, f = rig.m, rig.f
    rig.straight()
    for _ in range(rounds):
        zs = centre + np.linspace(-span / 2, span / 2, steps)
        cs = []
        for z in zs:
            f.defocus = float(z)
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)[64:-64, 64:-64]
            cs.append(im.std() / max(im.mean(), 1e-9))
        i = int(np.argmin(cs))
        if 0 < i < steps - 1:
            y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
            den = y0 - 2 * y1 + y2
            dz = 0.5 * (y0 - y2) / den if den > 0 else 0.0
            centre = float(zs[i] + dz * (zs[1] - zs[0]))
        else:
            centre = float(zs[i])
        span /= 4
    return centre


def _attempt(rig, z_a):
    try:
        return _tilt_focus(rig, z_a)
    except Exception:                                           # an unexpected failure is treated like "no signal"
        try:
            rig.straight()
        except Exception:
            pass
        return None


def run(m, **_ignored):
    rig = _Rig(m)
    z_a = float(rig.f.defocus)
    try:
        z = _attempt(rig, z_a)
        method = "tilt"
        if z is None:                                           # featureless field? look somewhere else once
            try:
                p = m.specimen.stage.position
                m.specimen.stage.absolute_move(StagePosition(x=p.x + 1.5e-6, y=p.y + 1.0e-6, a=0.0, b=0.0))
            except Exception:
                pass
            z = _attempt(rig, z_a)
            method = "tilt-moved"
        if z is None:
            z = _contrast_search(rig, z_a)
            method = "contrast"
        rig.straight()
        rig.f.defocus = float(z)
        return {"defocus_m": float(z), "n_images": rig.n, "method": method}
    except Exception as exc:                                    # leave the beam straight and return what we have
        try:
            rig.straight()
            m.optics.deflectors.beam_tilt = (0.0, 0.0)
            rig.f.defocus = float(z_a)
        except Exception:
            pass
        return {"defocus_m": float(z_a), "error": str(exc)}
