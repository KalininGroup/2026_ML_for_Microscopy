"""Eucentric height by the stage-tilt parallax (TEM, Au on holey carbon).

Physics: a specimen point at height e above the tilt axis moves sideways by e*sin(alpha) when the stage tilts
by alpha. Two images at alpha_a and alpha_b are shifted by D = e*(sin a_b - sin a_a)/pixel along the image
direction perpendicular to the tilt axis. The eucentric height is the Z at which D vanishes; D is linear in Z
with a known slope magnitude 1/pixel per unit sin (pixel size is read from the image metadata, and the stage's
read-back tilt is used, because small tilts land up to ~0.03 deg short). Only the direction and the sign of the
slope are instrument-specific; they come from the measurements.
The specimen (thin carbon, Au particles) is a weak phase object: in focus it shows almost no contrast, so the
objective is defocused on purpose (-30 um; +30 um if the first pair shows no contrast, i.e. the stage
error itself cancels the -30 um) while measuring. The lens defocus does not change the geometric
parallax (a beam-tilt-induced image shift is the same in both images of a pair and cancels).

Steps (about 46 kx, beam spread to fill the field, 2 s exposure against shot noise):
 1. image at the present tilt (no move) and at +0.1 deg, at the start Z -> D1 gives |e| (to ~1 %) and the
    parallax direction; sign unknown.
 2. move Z by |e| towards the nominal stage Z = 0 (sign guess) and measure a pair. For |e| <= 30 um the
    tilt is small enough that even a wrong guess (then z - z_euc = 2|e|) keeps the parallax inside the field;
    comparing with both hypotheses (parallax ~0 or ~2*D1) gives the sign. For larger |e| the tilt is large
    (precise if the guess was right); a wrong guess shows no strong correlation peak -> other side.
 3. if the predicted error of that correction (0.5 % of it + 3 sigma of the sub-pixel shift) is above 0.3 um,
    move to the estimate and measure once more with the largest tilt the remaining uncertainty allows
    (up to +-1.5 deg) -> final correction.
 Then tilt back to 0, objective focus and intensity back to where they were (the magnification stays at
 about 46 kx: switching it back costs 1-3 s and the task does not need it).
"""
import math
import time

import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set the stage Z to the eucentric height from the image parallax of stage tilt pairs.",
         "parameters": {"mag": 46000, "exposure": 2.0, "size": 512, "lens_defocus_um": -30.0,
                        "alpha1_deg": 0.1, "alpha2_deg": 1.5, "max_pairs": 4}}

XY_MOVES = [(2.5e-6, 2.5e-6), (-2.5e-6, -2.5e-6)]   # sideways moves to a new field (field ~1.3 um at 46 kx)
MIN_SIN = 2e-4        # smallest usable sin difference of a pair
Q_LOW = 20.0          # first pair below this: no usable contrast or overlap
Q_MIN = 15.0          # correlation peak / rms below this: the two images do not overlap
MAX_PX = 140         # largest parallax (px of 512) still measured reliably by phase correlation
SCALE_ERR = 0.005     # relative error of the parallax scale (pixel size, read-back tilt, Z step)
GOOD_ENOUGH = 0.3e-6  # stop when the predicted error is below this (target 0.5 um)
E_SPLIT = 30e-6      # above this start error, the second pair uses a large tilt
Q_STRONG = 50.0       # peak quality of a genuine overlap (wrong-side pairs at large tilt gave <= 17)
SIG_PX = 0.2          # typical error of the sub-pixel shift (px)


def _log(*a):
    print(*a, flush=True)


def _acq(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure)
    px = float(im.metadata.binary_result.pixel_size.x)
    return np.asarray(im.data, dtype=float), px


def _tukey(n, frac=0.3):
    """Window that is flat in the middle and falls off over frac/2 of the width at each edge."""
    x = np.arange(n) / max(n - 1, 1)
    w = np.ones(n)
    k = frac / 2
    lo, hi = x < k, x > 1 - k
    w[lo] = 0.5 * (1 - np.cos(np.pi * x[lo] / k))
    w[hi] = 0.5 * (1 - np.cos(np.pi * (1 - x[hi]) / k))
    return w


_FILT = {}


def _filters(shape):
    """Tukey window (real space) and band-pass (difference of Gaussians, sigma 1.5 and 20 px, Fourier space)."""
    if shape not in _FILT:
        fy = np.fft.fftfreq(shape[0])[:, None]
        fx = np.fft.fftfreq(shape[1])[None, :]
        f2 = fy ** 2 + fx ** 2
        band = np.exp(-2 * np.pi ** 2 * 1.5 ** 2 * f2) - np.exp(-2 * np.pi ** 2 * 20.0 ** 2 * f2)
        _FILT[shape] = (np.outer(_tukey(shape[0]), _tukey(shape[1])), band)
    return _FILT[shape]


def _spec(a):
    w, band = _filters(a.shape)
    a = a / max(float(a.mean()), 1e-9) - 1.0
    return np.fft.fft2(a * w) * band


def _shift(a, b):
    """Shift (rows, cols) between two images, and a peak quality (peak / rms of the correlation map).
    Filtering and correlation in Fourier space (2 forward FFTs, 1 inverse); sub-pixel peak by a parabola
    through the peak and its neighbours (the band-pass makes the peak a few pixels wide)."""
    A, B = _spec(a), _spec(b)
    cc = np.fft.ifft2(A * np.conj(B)).real
    i, j = np.unravel_index(int(np.argmax(cc)), cc.shape)
    n0, n1 = cc.shape

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0

    di = sub(cc[(i - 1) % n0, j], cc[i, j], cc[(i + 1) % n0, j])
    dj = sub(cc[i, (j - 1) % n1], cc[i, j], cc[i, (j + 1) % n1])
    pk = np.array([i + di, j + dj], dtype=float)
    pk = np.where(pk > np.array([n0, n1]) / 2, pk - np.array([n0, n1]), pk)
    q = float(cc[i, j] / (np.abs(cc).std() + 1e-12))
    return pk, q


def _tilt(m, a_rad, z=None):
    if z is None:
        m.specimen.stage.absolute_move(StagePosition(a=float(a_rad)))
    else:                                               # Z and tilt in one stage move
        m.specimen.stage.absolute_move(StagePosition(z=float(z), a=float(a_rad)))
    return float(m.specimen.stage.position.a)


class _Pairs:
    """Tilt pairs in alternating order (saves a tilt move). Returns parallax in px per unit sin difference."""

    def __init__(self, m, size, exposure):
        self.m, self.size, self.exp, self.sign, self.px, self.n = m, size, exposure, 1.0, None, 0
        self.pending_z = None                           # Z to set together with the next tilt

    def measure(self, alpha, a_now=None):
        """a_now given: the first image is taken at the present tilt (no stage move), the second at +-alpha."""
        t = time.time()
        sgn = self.sign
        if a_now is not None and self.pending_z is None:
            sgn = 1.0 if a_now < alpha / 2 else -1.0
            aa = a_now
        else:
            aa = _tilt(self.m, -sgn * alpha, self.pending_z)
        self.pending_z = None
        ima, px = _acq(self.m, self.size, self.exp)
        ab = _tilt(self.m, sgn * alpha)
        imb, _ = _acq(self.m, self.size, self.exp)
        self.sign, self.px, self.n = -sgn, px, self.n + 2
        if sgn > 0:
            sh, q = _shift(ima, imb)
            s = math.sin(ab) - math.sin(aa)
        else:                                           # taken at (+a, -a): order as (-a, +a)
            sh, q = _shift(imb, ima)
            s = math.sin(aa) - math.sin(ab)
        self.last_sin = abs(s)
        _log(f"  pair {math.degrees(alpha):.2f}deg took {time.time()-t:.1f}s D={sh} q={q:.1f} sin={s:.5f}")
        if abs(s) < MIN_SIN:                            # the stage hardly tilted (backlash): no information
            return np.zeros(2), 0.0
        return sh / s, q


def run(microscope, mag=46000, exposure=2.0, size=512, lens_defocus_um=-30.0, alpha1_deg=0.1, alpha2_deg=1.5,
        max_pairs=4):
    m = microscope
    t0 = time.time()
    o = m.optics
    st = m.specimen.stage
    int0, df0 = o.intensity, o.focusing.tem.defocus
    pos = st.position
    z0, a_start = float(pos.z), float(pos.a)
    x0, y0 = float(pos.x), float(pos.y)
    zbest = z0
    verified = xy_moved = False
    out = {"z_start_m": z0}
    P = None
    try:
        mags = list(o.magnification.available_values)
        o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        o.intensity = max(min(int0 + 0.4, 1.0), 0.85)    # spread the beam well past crossover: even field
        o.focusing.tem.defocus = lens_defocus_um * 1e-6
        P = _Pairs(m, size, exposure)
        a2 = math.radians(alpha2_deg)

        a1 = math.radians(alpha1_deg)
        # first image at the present tilt if the stage is (nearly) untilted, else a normal pair
        D1, q1 = P.measure(a1, a_now=a_start if abs(a_start) < a1 else None)
        px = P.px
        # recovery when the first pair has no trustworthy peak (normal runs never enter these steps):
        #  1. total defocus near 0 (z - z_euc cancels the lens defocus): defocus to the other side;
        #  2. error beyond the range of the small tilt: 3x smaller tilt (both lens settings);
        #  3. empty or featureless field (a hole): move 3.5 um sideways (holes are ~1-5 um), both lens settings.
        steps = [("flip", None), ("tilt", None), ("flip", None), ("move", XY_MOVES[0]), ("flip", None),
                 ("move", XY_MOVES[1])]
        for what, dxy in steps:
            if q1 >= Q_LOW:
                break
            if what == "flip":
                lens_defocus_um = -lens_defocus_um
                o.focusing.tem.defocus = lens_defocus_um * 1e-6
            elif what == "move":
                xy_moved = True
                st.absolute_move(StagePosition(x=x0 + dxy[0], y=y0 + dxy[1]))
            else:
                a1 /= 3
            D1, q1 = P.measure(a1)
            _log(f"  recovery '{what}': q={q1:.1f}")
        if q1 < Q_LOW:
            raise RuntimeError("no trustworthy parallax in the first pair")
        e_abs = float(np.hypot(*D1)) * px                  # |z - z_euc| at the start
        _log(f"pair1 z={z0*1e6:.2f}um |e|={e_abs*1e6:.2f}um q={q1:.1f}")
        if e_abs <= 0.3e-6:
            verified = True                                 # already within the tolerance: stay
        else:
            u = D1 / np.hypot(*D1)                          # parallax direction for z - z_euc of unknown sign
            # hypothesis s: z_euc = z0 - s*e_abs, i.e. D = s*u/px * (z - z_euc)
            # guess the sign: the stage is built so that its nominal Z = 0 is close to eucentric, so try the
            # candidate nearer to Z = 0 first (only saves time; the measurement decides the sign)
            g = -1.0 if abs(z0 + e_abs) <= abs(z0 - e_abs) else 1.0
            z = z0 - g * e_abs
            P.pending_z = z
            if e_abs <= E_SPLIT:
                # tilt small enough that even a wrong guess (z - z_euc = 2|e|) keeps the parallax in the field
                a_try = min(a2, math.asin(min(1.0, MAX_PX * px / (2 * 2 * e_abs))))
            else:
                # large error: a tilt small enough for the wrong case would be too imprecise for the right case;
                # use a large tilt sized for the right case and recognise a wrong guess by its missing peak
                a_try = min(a2, math.asin(min(1.0, MAX_PX * px / (2 * (0.02 * e_abs + 1e-6)))))
            D, q = P.measure(a_try)
            r_right = float(np.hypot(*D)) * px              # ~0 if the guess was right
            r_wrong = float(np.hypot(*(D * px - 2 * e_abs * u)))   # ~0 if wrong (then D*px = 2|e| u for either guess)
            perp = abs(float(D[0] * u[1] - D[1] * u[0])) * px
            _log(f"pair2 {math.degrees(a_try):.3f}deg q={q:.1f} r_right={r_right*1e6:.2f}um r_wrong={r_wrong*1e6:.2f}um perp={perp*1e6:.2f}um")
            if e_abs <= E_SPLIT:
                lim = 0.1 * e_abs + 1e-6
                valid = min(r_right, r_wrong) < lim         # consistent with one hypothesis (q may be low at a
                right = r_right <= r_wrong                  # large parallax; the fit to a hypothesis decides)
            else:                                           # right only with a strong peak near the expected place
                valid = right = q >= Q_STRONG and r_right < 0.02 * e_abs + 1e-6 and perp < 0.3e-6 + 0.03 * r_right
            if valid:
                sgn = g if right else -g
            else:                                           # no usable parallax: try the other candidate; it
                sgn = -g                                    # must itself show a small, clean parallax (below)
                z = z0 + g * e_abs
                P.pending_z = z
                D, q = P.measure(math.asin(min(1.0, MAX_PX * px / (2 * (0.1 * e_abs + 1e-6)))))
            _log(f"  sign {sgn:+.0f}")
            for i in range(max_pairs - 1):
                e = float(D @ (sgn * u)) * px              # z - z_euc along the measured direction
                perp = float(D[0] * u[1] - D[1] * u[0]) * px
                sig = SIG_PX * px / P.last_sin               # expected error of e from this pair
                if i == 0 and valid:
                    ok = True                               # already checked against a hypothesis above
                elif i == 0:                                # other candidate: must be near z_euc
                    ok = q >= Q_MIN and abs(perp) < 0.5e-6 + 0.03 * abs(e) and abs(e) < 0.1 * e_abs + 1e-6
                else:
                    ok = q >= Q_MIN and abs(perp) < 0.5e-6 + 0.03 * abs(e)
                _log(f"  z={z*1e6:.2f}um e={e*1e6:.3f}um perp={perp*1e6:.3f}um sigma={sig*1e6:.3f}um q={q:.1f} ok={ok}")
                if not ok:
                    break                                   # unconfirmed: keep the last confirmed estimate
                zbest = z - e
                verified = True
                # expected error after this correction: scale error of the parallax (<~0.5 %) + 3 sigma
                if SCALE_ERR * abs(e) + 3 * sig < GOOD_ENOUGH:
                    break
                if i == max_pairs - 2:
                    break
                z = zbest
                P.pending_z = z
                # next tilt: as large as the remaining uncertainty allows
                unc = 0.02 * abs(e) + 5 * sig + 0.5e-6
                D, q = P.measure(min(a2, math.asin(min(1.0, MAX_PX * px / (2 * unc)))))
        out.update(z_euc_m=float(zbest), e_start_abs_m=e_abs)
        if not verified:                                    # nothing confirmed: do not move on a guess
            zbest = z0
            out["note"] = "no confirmed measurement; Z left at the start"
    except Exception as ex:                                 # never stop with an error; only a confirmed
        out["error"] = repr(ex).encode("ascii", "replace").decode()   # estimate moves Z
        if not verified:
            zbest = z0
    finally:
        try:
            if xy_moved:                                    # back to the start field
                m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=float(zbest), a=0.0))
            else:
                m.specimen.stage.absolute_move(StagePosition(z=float(zbest), a=0.0))
        except Exception:
            pass
        try:
            o.focusing.tem.defocus = df0
        except Exception:
            pass
        try:
            o.intensity = int0
        except Exception:
            pass
    out["images"] = P.n if P else 0
    out["seconds"] = time.time() - t0
    return out
