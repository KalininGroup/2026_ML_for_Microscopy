"""Eucentric height by the stage-tilt parallax (TEM, Au on holey carbon).

Physics: a specimen point at height e above the tilt axis moves sideways by e*sin(alpha) when the stage tilts
by alpha. Two images at -alpha and +alpha are shifted by D = 2*e*sin(alpha)/pixel (in pixels, along the image
direction perpendicular to the tilt axis). The eucentric height is the Z at which D vanishes; D is linear in Z.
The specimen (thin carbon, Au particles) is a weak phase object: in focus it shows almost no contrast, so the
objective is defocused on purpose (-30 um) while measuring. The lens defocus does not change the geometric
parallax (a beam-tilt-induced shift is the same in both images of a pair and cancels).

Steps (about 46 kx, beam spread to fill the field, long exposure against shot noise, small tilt +-0.1 deg so
that even a 120 um error keeps the parallax well inside the field):
 1. pair at the start Z -> D1; |e| = |D1| * pixel / (sin a+ - sin a-) (only the sign is unknown).
 2. move Z by +|e| (sign guessed) and measure again -> D2. The two points give the parallax per metre of Z as a
    vector (direction, sign and scale measured on the instrument); solve the linear model for D = 0.
 3. if the guess was wrong (or the correction is still large), move there and measure once more, refit.
 Then tilt back to 0, objective focus, magnification and intensity back to where they were.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set the stage Z to the eucentric height from the image parallax of a stage tilt pair.",
         "parameters": {"mag": 46000, "exposure": 2.0, "size": 512, "lens_defocus_um": -30.0,
                        "alpha_deg": 0.1, "tol_um": 0.15, "max_pairs": 4}}


def _log(*a):
    print(*a, flush=True)


def _acq(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure)
    px = float(im.metadata.binary_result.pixel_size.x)
    return np.asarray(im.data, dtype=float), px


def _prep(a):
    a = a / max(float(a.mean()), 1e-9)
    hp = ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 20)
    return hp * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def _shift(a, b):
    """Shift (rows, cols) between two images, and a peak quality (peak / rms of the correlation map)."""
    A, B = _prep(a), _prep(b)
    sh, _, _ = phase_cross_correlation(A, B, upsample_factor=20, normalization=None)
    cc = np.abs(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B))))
    return np.array(sh, dtype=float), float(cc.max() / (cc.std() + 1e-12))


def _tilt(m, a_rad):
    m.specimen.stage.absolute_move(StagePosition(a=float(a_rad)))
    return float(m.specimen.stage.position.a)


class _Pairs:
    """Tilt pairs at alternating order (saves a tilt move): returns the parallax normalised to unit sin."""

    def __init__(self, m, alpha, size, exposure):
        self.m, self.alpha, self.size, self.exp, self.sign = m, alpha, size, exposure, 1.0
        self.px = None

    def measure(self, alpha=None):
        t = time.time()
        sgn = self.sign
        alpha = self.alpha if alpha is None else alpha
        aa = _tilt(self.m, -sgn * alpha)
        ima, px = _acq(self.m, self.size, self.exp)
        ab = _tilt(self.m, sgn * alpha)
        imb, _ = _acq(self.m, self.size, self.exp)
        self.sign = -sgn                                # next pair starts where this one ended
        self.px = px
        if sgn > 0:
            sh, q = _shift(ima, imb)
            s = math.sin(ab) - math.sin(aa)
        else:                                           # images were taken at (+a, -a): swap to (-a, +a)
            sh, q = _shift(imb, ima)
            s = math.sin(aa) - math.sin(ab)
        _log(f"  pair took {time.time()-t:.1f}s  D={sh} q={q:.1f} sin={s:.5f}")
        return sh / s, q                                # px per unit sin difference


def run(microscope, mag=46000, exposure=2.0, size=512, lens_defocus_um=-30.0, alpha_deg=0.1, tol_um=0.15,
        max_pairs=4):
    m = microscope
    t0 = time.time()
    o = m.optics
    st = m.specimen.stage
    mag0, int0, df0 = o.magnification.value, o.intensity, o.focusing.tem.defocus
    z0 = float(st.position.z)
    zbest = z0
    out = {"z_start_m": z0}
    zs, Ds = [], []
    try:
        mags = list(o.magnification.available_values)
        o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        o.intensity = int0 + 0.4                      # spread the beam so it fills the field
        o.focusing.tem.defocus = lens_defocus_um * 1e-6
        P = _Pairs(m, math.radians(alpha_deg), size, exposure)

        z = z0
        alpha = math.radians(alpha_deg)
        for i in range(max_pairs):
            D, q = P.measure(alpha)
            zs.append(z)
            Ds.append(D)
            if i == 0:
                e_abs = float(np.hypot(*D)) * P.px         # |e| from the pixel size (D is per unit sin)
                _log(f"pair1 z={z*1e6:.2f}um |e|~{e_abs*1e6:.2f}um")
                if e_abs < tol_um * 1e-6:
                    break
                step = min(e_abs, 45e-6)
                znew = z + step                             # sign unknown: guess
                # keep the parallax of the next pair inside ~110 px even if the guess is wrong
                emax = e_abs + step
                alpha = min(alpha, math.asin(min(1.0, 110 * P.px / (2 * emax))))
            else:
                Z = np.array(zs)
                A = np.array(Ds)
                # linear model D = k * (z - ze): fit k (2-vector) and c = -k*ze by least squares
                M = np.c_[Z - Z.mean(), np.ones(len(Z))]
                coef, *_ = np.linalg.lstsq(M, A, rcond=None)
                k, c = coef[0], coef[1]
                ze = Z.mean() - float(c @ k) / float(k @ k)
                kphys = 1.0 / P.px
                _log(f"pair{i+1} z={z*1e6:.2f}um |k|={math.sqrt(k @ k):.4g}/m (physics {kphys:.4g}) -> ze={ze*1e6:.3f}um")
                zbest = ze
                znew = ze
                resid = float(np.hypot(*D)) * P.px          # |e| at the current z, from this pair alone
                if resid < 2e-6 and abs(znew - z) < tol_um * 1e-6 * 3:
                    zbest = znew
                    break
                if resid < 2e-6:                            # last pair was near: the fit is good, finish
                    zbest = znew
                    break
            if i > 0:
                alpha = math.radians(alpha_deg)             # after a fit the remaining error is small
            z = znew
            st.absolute_move(StagePosition(z=float(z)))
        out.update(z_samples_m=zs, parallax_px=[list(map(float, d)) for d in Ds])
    except Exception as ex:                                 # keep the best estimate, never stop with an error
        out["error"] = repr(ex)
    finally:
        try:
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
        try:
            o.magnification.value = mag0
        except Exception:
            pass
    out["z_final_m"] = float(zbest)
    out["seconds"] = time.time() - t0
    return out
