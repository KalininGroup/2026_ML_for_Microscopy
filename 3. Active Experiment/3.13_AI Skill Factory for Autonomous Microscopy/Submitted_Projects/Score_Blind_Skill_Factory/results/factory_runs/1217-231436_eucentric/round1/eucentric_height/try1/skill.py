"""eucentric_height: set the stage Z to the eucentric height from the image shift produced by stage tilt.

Physics
  A feature at height e above (or below) the tilt axis moves sideways by  e * sin(alpha)  when the stage is tilted
  by alpha.  Comparing an image at -alpha with one at +alpha gives S = e * (sin(a+) - sin(a-)) / pixel, which is
  proportional to the height error e and vanishes only at the eucentric height.  Moving the stage Z by dz changes
  e by exactly dz, so S(z) is a straight line and its zero crossing is the eucentric Z.

Procedure
  0. The beam is left focused near its crossover by default, so the camera sees only a tiny spot and no specimen.
     Spread the beam with the C2 intensity knob (away from the crossover, checked from the image) and go to 28.5 kx
     (Au particles are easy to see, ~2 um field).  Stage tilt starts at 0.
  1. Coarse (calibrating) step: shift S_a(z_a) from the pair -alpha/+alpha with a small alpha (0.3 deg, so that
     even a 60 um error stays inside the field), move Z by +10 um, measure S_b.  The slope d = (S_b - S_a) / dz gives
     the sign and size of the shift per um of height error *measured on the instrument* (no hidden constant), and
     z* = z_a - (S_a . d) / (d . d) is the first estimate of the eucentric Z.  Go there.
  2. Fine steps: repeat the pair with larger alpha (1.5 deg, then 3 deg).  The slope is rescaled with the tilt
     actually read back from the stage (slope is proportional to sin(a+) - sin(a-)); z -= (S . d) / (d . d).
     Stop when the correction is below 0.05 um.
  Image shifts are measured with a normalised cross-correlation of a band-pass-filtered central patch against the
  other frame (sub-pixel by a parabola); a measurement is accepted only if the correlation peak stands out of the
  noise and does not sit at the search border.  If it is not accepted alpha is reduced (shift too large) or enlarged
  (no response) and the measurement repeated.  Tilt is returned to 0 at the end.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import match_template
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set the stage Z to the eucentric height: tilt +-alpha, measure the image shift (proportional "
                        "to the height error), calibrate its slope with a known Z step, iterate with larger alpha.",
         "parameters": {"mag": 28500, "alpha_deg": 0.2, "dz_cal_um": 10.0, "tol_um": 0.05, "max_fine": 3}}

_N = 512
_EXPO = 0.2


# ----------------------------------------------------------------------------------------------- images
def _grab(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, _N, _EXPO)
    return im.data.astype(float), float(im.metadata.binary_result.pixel_size.x)


def _prep(im):
    return gaussian_filter(im, 1.5) - gaussian_filter(im, 10.0)


def _parab(y0, y1, y2):
    den = y0 - 2.0 * y1 + y2
    return 0.5 * (y0 - y2) / den if den < 0 else 0.0


def _match(a, b, smax):
    """(dy, dx, quality) in px: the central patch of a is found in b displaced by (dy, dx); None if unreliable."""
    n = a.shape[0]
    t = a[smax:n - smax, smax:n - smax]
    r = match_template(b, t)
    k = np.unravel_index(int(np.argmax(r)), r.shape)
    peak = float(r[k])
    mask = np.ones(r.shape, bool)
    mask[max(k[0] - 4, 0):k[0] + 5, max(k[1] - 4, 0):k[1] + 5] = False
    rest = r[mask]
    q = (peak - float(rest.mean())) / (float(rest.std()) + 1e-9)
    if k[0] in (0, r.shape[0] - 1) or k[1] in (0, r.shape[1] - 1):
        return None
    dy = k[0] + _parab(r[k[0] - 1, k[1]], peak, r[k[0] + 1, k[1]]) - smax
    dx = k[1] + _parab(r[k[0], k[1] - 1], peak, r[k[0], k[1] + 1]) - smax
    if q < 8.0 or peak < 0.04:
        return None
    return np.array([dy, dx]), q


def _shift(a, b, smax):
    """Shift of b relative to a (px, 2-vector) and quality.  Matched both ways (a->b and b->a); the two must agree,
    which rejects the accidental peaks that appear when the true shift is beyond the search range."""
    f = _match(a, b, smax)
    if f is None:
        return None
    g = _match(b, a, smax)
    if g is None or float(np.hypot(*(f[0] + g[0]))) > 2.0:
        return None
    return 0.5 * (f[0] - g[0]), min(f[1], g[1])


# ----------------------------------------------------------------------------------------------- stage
def _tilt(m, deg):
    m.specimen.stage.absolute_move(StagePosition(a=math.radians(deg)))
    return float(m.specimen.stage.position.a)


def _z(m):
    return float(m.specimen.stage.position.z)


def _goto_z(m, z):
    m.specimen.stage.absolute_move(StagePosition(z=float(z)))
    return _z(m)


def _measure(m, alpha_deg, smax, state):
    """S (px, 2-vector) between the -alpha and +alpha frames at the present Z, and sin(a+) - sin(a-)."""
    order = (alpha_deg, -alpha_deg) if state["a"] > 0 else (-alpha_deg, alpha_deg)   # fewest tilt moves
    frames = {}
    angles = {}
    for ang in order:
        key = ang < 0                                              # True: the -alpha frame
        angles[key] = _tilt(m, ang)
        im, px = _grab(m)
        frames[key] = _prep(im)
        state["px"] = px
    state["a"] = angles[order[1] < 0]
    res = _shift(frames[True], frames[False], smax)           # -alpha frame -> +alpha frame
    if res is None:
        return None
    sd = math.sin(angles[False]) - math.sin(angles[True])
    return res[0], sd, res[1]


def _measure_robust(m, alpha_deg, smax, state, tries=3):
    """Measurement with automatic alpha reduction when the correlation fails (shift too large)."""
    a = alpha_deg
    for _ in range(tries):
        r = _measure(m, a, smax, state)
        if r is not None:
            return r, a
        a *= 0.3
    return None, a


# ----------------------------------------------------------------------------------------------- set-up
def _setup(m, mag):
    _tilt(m, 0.0)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    # spread the beam: the crossover (a tiny bright spot, no specimen visible) lies near the middle of the range
    best = None
    for val in (0.25, 0.75, 0.1, 0.9):
        m.optics.intensity = float(val)
        im, _ = _grab(m)
        med = float(np.median(im))
        if med > 50 and float(im.max()) < 4.0 * med:
            return val
        if best is None or (med > 0 and im.max() / med < best[1]):
            best = (val, im.max() / max(med, 1e-9))
    m.optics.intensity = float(best[0])
    return best[0]


# ----------------------------------------------------------------------------------------------- the skill
def run(microscope, mag=28500, alpha_deg=0.2, dz_cal_um=10.0, tol_um=0.05, max_fine=3, **params):
    m = microscope
    log = {"steps": []}
    z_start = None
    try:
        z_start = _z(m)
        log["intensity"] = _setup(m, mag)
        state = {"a": 0.0, "px": None}
        za = _z(m)

        # ---- step 1: two-point calibration with a small alpha
        d_unit = None
        a_use = alpha_deg
        for _ in range(4):
            ra, a_use = _measure_robust(m, a_use, 128, state)
            if ra is None:
                break
            sa, sd_a, qa = ra
            z_b = _goto_z(m, za + dz_cal_um * 1e-6)
            dzu = (z_b - za) * 1e6
            rb = _measure(m, a_use, 128, state)
            if rb is None or abs(dzu) < 1e-3:
                _goto_z(m, za)
                a_use *= 0.3
                continue
            sb, sd_b, qb = rb
            d = (sb - sa) / dzu                                    # px per um at this alpha
            sdm = 0.5 * (sd_a + sd_b)
            ratio = float(np.hypot(*d)) / max(abs(sdm) * 1e3 / (state["px"] * 1e9), 1e-9)   # measured / geometric
            if ratio < 0.25:                                       # no response: tilt too small to see
                _goto_z(m, za)
                a_use *= 3.0
                continue
            if ratio > 4.0:                                        # implausibly large: wrong match, shift too big
                _goto_z(m, za)
                a_use *= 0.3
                continue
            d_unit = d / sdm                                      # px per um per unit (sin a+ - sin a-)
            dz = -float(np.dot(sa, d)) / float(np.dot(d, d))
            _goto_z(m, za + dz * 1e-6)
            log["steps"].append({"cal": True, "alpha": a_use, "S_a": sa.tolist(), "d": d.tolist(), "dz_um": dz})
            break

        # ---- step 2: refine with larger alpha, slope rescaled by the measured tilt
        if d_unit is not None:
            alpha = max(1.5, 3.0 * a_use)
            for i in range(max_fine):
                r, alpha_ok = _measure_robust(m, alpha, 64, state)
                if r is None:
                    break
                s, sd, q = r
                d = d_unit * sd
                dz = -float(np.dot(s, d)) / float(np.dot(d, d))
                dz = max(-30.0, min(30.0, dz))
                log["steps"].append({"fine": i, "alpha": alpha_ok, "S": s.tolist(), "dz_um": dz, "q": q})
                _goto_z(m, _z(m) + dz * 1e-6)
                if abs(dz) < tol_um:
                    break
                alpha = min(3.0, alpha * 2.0) if alpha_ok == alpha else alpha_ok
        log["ok"] = d_unit is not None
    except Exception as e:                                           # never raise: leave the best state we have
        log["error"] = repr(e)
    try:
        _tilt(m, 0.0)
    except Exception:
        pass
    try:
        log["z_start_um"] = None if z_start is None else z_start * 1e6
        log["z_end_um"] = _z(m) * 1e6
    except Exception:
        pass
    return log
