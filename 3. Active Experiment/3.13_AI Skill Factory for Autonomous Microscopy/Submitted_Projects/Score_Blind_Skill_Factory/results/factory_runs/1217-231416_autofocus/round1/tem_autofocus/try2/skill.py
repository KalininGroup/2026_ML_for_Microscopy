"""TEM autofocus by beam-tilt image displacement, measured only where the image has contrast (6 short exposures).

Physics: tilting the illumination by +t and -t displaces the image of an object that is dz away from the Gaussian
image plane by about 2*t*dz in opposite directions, so the displacement between the +t and -t images is linear in the
objective setting z:  s(z) = k * (z - z_focus)  (k = pixel size x tilt calibration, measured here from the images;
aberrations and misalignment only add a small offset).  Its sign tells on which side of focus we are.
The displacement is measured by sub-pixel cross correlation of band-passed, windowed images.

Where the measurement is good and where it is not: close to focus (|defocus| < ~0.7 um) the phase contrast of the
carbon film vanishes, the +t / -t images hardly correlate (rho ~ 0.15) and the correlation peak wanders by +-1..3 px
(= +-40..110 nm).  Far from focus (|defocus| > ~1 um) the same pairs are good to ~0.2 px (~8 nm).  So the focus is
never measured AT focus; it is interpolated from pairs on both sides of it.

Procedure
 1. Pair at the current setting z_a -> s_a;  pair at z_a + 1 um -> s_b;  k = (s_b - s_a) / 1 um (checked: the
    displacements must be along k, i.e. the field has usable features).  Zero of the line -> first estimate z0.
 2. Pair at z0 -+ 1.3 um, on the side of focus opposite to the pairs of step 1 (strong contrast zone) -> s_c.
 3. Weighted straight-line fit of the displacement along k against z over all pairs (pairs with a small displacement,
    i.e. weak contrast, have a low weight); focus = zero of the line.  If a pair disagrees with the line by > 1 px
    (a wrongly located correlation peak) one more pair is taken on the other side and the worst pair is dropped.
 4. Featureless field: step the stage once and redo 1-3; last resort: contrast-minimum search (a thin specimen shows
    the least contrast at focus).
The beam is returned to the untilted position and the objective is set to the focus (no check shot at focus: it would
be the noisiest measurement of all).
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
OFFSET = 1.3e-6       # distance from the estimated focus of the interpolation pair (m): strong-contrast zone
SIZE = 512            # camera pixels
EXPOSURE = 0.1        # s
MIN_SHIFT_PX = 8.0    # displacement change over DZ_CAL needed to call the measurement "a signal"
GOOD_PX = 18.0        # |displacement along k| above which a pair is in the strong-contrast zone (~0.7 um)
MAX_RESID_PX = 1.0    # a pair farther than this from the fitted line is suspect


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


def _line(z, u):
    """Weighted straight line u = kap * (z - z0) through the pairs; weak (small |u|) pairs count little."""
    z, u = np.asarray(z, float) * 1e6, np.asarray(u, float)     # z in um here, slope in px / um
    if len(z) == 2:
        kap = (u[1] - u[0]) / (z[1] - z[0])
        return kap, (z[0] - u[0] / kap) * 1e-6
    w = np.where(np.abs(u) >= GOOD_PX, 1.0, 0.1)
    zr = float(np.average(z, weights=w))
    kap, b = np.polyfit(z - zr, u, 1, w=np.sqrt(w))
    return kap, (zr - b / kap) * 1e-6


def _tilt_focus(rig, z_a):
    """Return the focus setting from beam-tilt displacements, or None when the measurement is not trustworthy."""
    s_a = rig.pair(z_a)
    s_b = rig.pair(z_a + DZ_CAL)
    k = (s_b - s_a) / DZ_CAL                                    # px per metre of objective setting
    nk = float(np.linalg.norm(k))
    if nk * DZ_CAL < MIN_SHIFT_PX or not (_aligned(s_a, k) and _aligned(s_b, k)):
        return None
    kh = k / nk
    zs = [z_a, z_a + DZ_CAL]
    us = [float(s_a @ kh), float(s_b @ kh)]
    ss = [s_a, s_b]
    kap, z0 = _line(zs, us)
    for step in range(3):
        below = sum(z < z0 for z in zs)
        side = 1.0 if below > len(zs) - below else -1.0         # the side of focus that has fewer pairs so far
        s = rig.pair(z0 + side * OFFSET)
        if not _aligned(s, k):
            return None
        zs.append(z0 + side * OFFSET); ss.append(s); us.append(float(s @ kh))
        kap, z0 = _line(zs, us)
        resid = np.abs(np.asarray(us) - kap * (np.asarray(zs) - z0) * 1e6)
        strong = np.abs(np.asarray(us)) >= GOOD_PX
        if step >= 1 and len(zs) >= 4 and resid[strong].max() > MAX_RESID_PX:
            i = int(np.argmax(np.where(strong, resid, 0.0)))     # drop the pair that disagrees most
            zs.pop(i); us.pop(i); ss.pop(i)
            kap, z0 = _line(zs, us)
            resid = np.abs(np.asarray(us) - kap * (np.asarray(zs) - z0) * 1e6)
            strong = np.abs(np.asarray(us)) >= GOOD_PX
        if len(zs) >= 3 and (resid[strong].max() if strong.any() else 0.0) <= MAX_RESID_PX:
            return z0
    return z0 if abs(z0 - z_a) < 8e-6 else None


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
