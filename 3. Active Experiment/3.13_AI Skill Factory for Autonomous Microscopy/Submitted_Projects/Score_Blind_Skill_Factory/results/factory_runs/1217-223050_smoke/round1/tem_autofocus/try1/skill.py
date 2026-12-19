"""TEM autofocus from the beam-tilt image shift (4 camera images instead of 27).

Physics: tilting the illumination by an angle theta displaces the image of a specimen that lies a defocus df away
from the object plane by  df * theta  (geometric optics).  Two images at tilts -theta and +theta therefore differ
by a lateral shift  s = 2 * theta * df : it is linear in the defocus, carries the sign of the defocus, and is exactly
zero at Gaussian focus.  (A shift measured against an *untilted* image is biased by the tilt pivot and by the low
contrast near focus, so the symmetric +/- pair is used.)  Spherical aberration and astigmatism change s only by
terms of order theta^3, negligible at theta = 0.01.

Procedure
  1. Image at tilt -theta.  A field without structure (a hole: pure shot noise, whose neighbouring pixels are
     uncorrelated) cannot be focused, so the stage is stepped over rings of neighbouring fields until a field with
     structure is found (the defocus does not depend on x, y; the stage is moved back at the end).
     Then the image at +theta: phase cross-correlation (sub-pixel, upsample 20) gives the 2-D shift s1 at the
     starting lens defocus z1, and the overlap correlation q checks that it can be trusted.
  2. Where to look next: the nominal relation s = 2*theta*df/pixel_size (pixel size from the image metadata) gives
     z2 = z1 - s1/slope_nominal.  A second pair is taken at z2.
  3. The two points (z1, s1), (z2, s2) give the real slope of this instrument by the secant,
     v = (s2 - s1)/(z2 - z1)  (2-D vector, so any image rotation is absorbed), and the zero crossing
     z0 = z2 - (s2 . v)/(v . v).  The nominal slope only decides where the probe is placed, never the answer; because
     z2 is already within ~1 % of the focus, the extrapolation is tiny.  If the secant step is long or the slope is
     implausible, the loop measures again at the new estimate (at most 3 extra pairs).
  4. The lens defocus is set to z0.  Beam tilt (and the stage, if it had to move) are restored.
Typical cost: 4 images, ~1.4 s, residual defocus below ~15 nm.
"""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage.registration import phase_cross_correlation

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective lens by the shift between two images taken with the beam tilted by "
                        "-theta and +theta (shift = 2*theta*defocus); the slope is calibrated by a second pair.",
         "parameters": {}}

_TH = 0.01          # beam tilt of each image of a pair (deflector units)
_EXP = 0.2          # exposure of each image [s]
_Q_MIN = 0.2        # minimum normalised correlation of a pair for the shift to be trusted
_R_MIN = 0.03       # minimum neighbour-pixel correlation |(rx, ry)| of the high-passed image (white noise: ~0.004)
_DZ_MIN = 300e-9    # smallest probe step for the slope calibration [m]
_DZ_MAX = 7e-6      # never go further than this from the starting defocus [m]
_ACCEPT = 200e-9    # a secant step shorter than this needs no further check [m]
_RINGS = (0.8e-6, 1.6e-6, 2.6e-6, 3.6e-6)   # stage search radii for fields without structure [m]


def _snap(m, info):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, _EXP)
    info["images"] += 1
    try:
        px = float(im.metadata.binary_result.pixel_size.x)
    except Exception:
        px = 0.6e-9
    if not (px > 0):
        px = 0.6e-9
    return im.data.astype(float), px


def _tilted(m, info, t0, sign):
    m.optics.deflectors.beam_tilt = (t0[0] + sign * _TH, t0[1])
    return _snap(m, info)


def _structured(a):
    """True if the image has spatial structure: lag-1 correlation of its high-passed version (white noise: 0)."""
    hp = (a - ndi.gaussian_filter(a, 10))[16:-16, 16:-16]
    if not np.all(np.isfinite(hp)) or hp.std() <= 0:
        return False
    rx = np.corrcoef(hp[:, :-1].ravel(), hp[:, 1:].ravel())[0, 1]
    ry = np.corrcoef(hp[:-1].ravel(), hp[1:].ravel())[0, 1]
    # the tilted-beam image is anisotropic (one axis can even be slightly anti-correlated), so use both axes together
    return bool(np.hypot(rx, ry) > _R_MIN)


def _ncc(a, b, sh):
    """Normalised correlation of a and b over their overlap after registering b onto a by the shift sh."""
    r, c = int(round(sh[0])), int(round(sh[1]))
    h, w = a.shape
    a2 = a[max(r, 0):h + min(r, 0), max(c, 0):w + min(c, 0)]
    b2 = b[max(-r, 0):h + min(-r, 0), max(-c, 0):w + min(-c, 0)]
    if a2.size < 400 or b2.shape != a2.shape:
        return 0.0
    a2 = a2 - a2.mean()
    b2 = b2 - b2.mean()
    den = np.sqrt((a2 ** 2).sum() * (b2 ** 2).sum())
    return float((a2 * b2).sum() / den) if den > 0 else 0.0


def _shift(a, b):
    sh = np.asarray(phase_cross_correlation(a, b, upsample_factor=20)[0], float)
    return sh, _ncc(a, b, sh)


def _pair(m, info, t0):
    """Images at beam tilt -theta and +theta. Returns (shift [px, 2-vector], quality, pixel size)."""
    a, px = _tilted(m, info, t0, -1)
    b, _ = _tilted(m, info, t0, +1)
    sh, q = _shift(a, b)
    return sh, q, px


def _signed_norm(sh):
    """Length of the shift with the sign of its row component (the tilt-x shift is mostly along rows)."""
    return float(np.hypot(sh[0], sh[1])) * (1.0 if sh[0] >= 0 else -1.0)


def run(m, **params):
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    stage = m.specimen.stage
    z_start = float(f.defocus)
    best = z_start
    info = {"images": 0, "pairs": 0, "stage_search": 0, "error": None, "q": []}
    try:
        t = d.beam_tilt
        t0 = (float(t.x), float(t.y))
    except Exception:
        t0 = (0.0, 0.0)
    moved = np.zeros(2)                       # stage displacement made by the field search [m]

    def go(cx, cy):
        nonlocal moved
        step = np.array([cx, cy]) - moved
        stage.relative_move(StagePosition(x=float(step[0]), y=float(step[1])))
        moved = np.array([cx, cy])
        info["stage_search"] += 1

    try:
        cands = iter([(r * np.cos(k * np.pi / 3), r * np.sin(k * np.pi / 3)) for r in _RINGS for k in range(6)])
        # --- 1. first pair at the starting defocus, on a field that has structure
        a, px = _tilted(m, info, t0, -1)
        while not _structured(a):
            go(*next(cands))                  # StopIteration (no field found) is caught below
            a, px = _tilted(m, info, t0, -1)
        b, _ = _tilted(m, info, t0, +1)
        sh1, q1 = _shift(a, b)
        info["pairs"] += 1
        info["q"].append(round(q1, 2))
        if q1 < _Q_MIN:                       # structure but no correlation: look once more, then elsewhere
            sh1, q1, px = _pair(m, info, t0)
            info["pairs"] += 1
            info["q"].append(round(q1, 2))
        while q1 < _Q_MIN:
            go(*next(cands))
            sh1, q1, px = _pair(m, info, t0)
            info["pairs"] += 1
            info["q"].append(round(q1, 2))
        slope_nom = 2.0 * _TH / px            # px of shift per metre of defocus (nominal; only used to choose probes)
        pts = [(z_start, sh1)]
        best = z_start - _signed_norm(sh1) / slope_nom     # nominal one-pair estimate (fallback answer)
        z_next = best
        slope_seen = None
        # --- 2./3. probe near the guessed focus, calibrate the slope by the secant, jump to the zero crossing
        for it in range(4):
            z_a = pts[-1][0]
            if abs(z_next - z_a) < _DZ_MIN and len(pts) == 1:
                z_next = z_a + (_DZ_MIN if z_next >= z_a else -_DZ_MIN)
            z_next = float(np.clip(z_next, z_start - _DZ_MAX, z_start + _DZ_MAX))
            f.defocus = z_next
            sh, q, _ = _pair(m, info, t0)
            info["pairs"] += 1
            info["q"].append(round(q, 2))
            if q < _Q_MIN:                    # the pair did not correlate: keep the best estimate so far
                break
            pts.append((z_next, sh))
            (za, sa), (zb, sb) = pts[-2], pts[-1]
            v = (sb - sa) / (zb - za)
            vv = float(v @ v)
            ratio = np.sqrt(vv) / slope_nom
            if vv > 0 and 0.3 < ratio < 3.0 and v[0] > 0:
                z0 = zb - float(sb @ v) / vv
                slope_seen = float(np.sqrt(vv))
            else:                              # implausible slope: step by the nominal slope instead
                z0 = zb - _signed_norm(sb) / slope_nom
            best = z0
            if abs(z0 - zb) < _ACCEPT and slope_seen is not None:
                break
            z_next = z0
        info["slope_ratio"] = None if slope_seen is None else round(slope_seen / slope_nom, 4)
    except StopIteration:
        best = z_start
        info["error"] = "no field with structure found"
    except Exception as ex:                    # leave the instrument in the best state we reached
        info["error"] = repr(ex)
    finally:
        try:
            d.beam_tilt = t0
        except Exception:
            pass
        try:
            if np.any(moved != 0):
                stage.relative_move(StagePosition(x=float(-moved[0]), y=float(-moved[1])))
        except Exception:
            pass
        try:
            f.defocus = float(best)
        except Exception:
            pass
    info["defocus_m"] = float(best)
    return info
