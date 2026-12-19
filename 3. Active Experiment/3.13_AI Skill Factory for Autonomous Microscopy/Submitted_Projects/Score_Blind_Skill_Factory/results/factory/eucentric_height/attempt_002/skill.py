"""Eucentric height by the stage-tilt parallax (TEM, Au on holey carbon).

Physics: a specimen point at height e above the tilt axis moves sideways by e*sin(alpha) when the stage tilts
by alpha. Two images at -alpha and +alpha are shifted by 2*e*sin(alpha) (in the image plane, along the direction
perpendicular to the tilt axis, rotated by the image rotation). The eucentric height is the Z at which that
shift vanishes. The specimen (thin carbon, Au particles) is a weak phase object: in focus it shows almost no
contrast, so the objective is defocused on purpose (-30 um) while the parallax is measured; the defocus does not
change the geometric parallax (any beam-tilt-induced shift is the same in both images and cancels).

Steps (medium magnification ~46 kx, beam spread to fill the field, long exposure against shot noise):
 1. small tilt pair (+-0.12 deg, so that even 90 um stays inside the field) at the start Z -> shift vector D1, |e| from pixel size and tilt angle.
 2. move Z by half that amount (sign unknown), measure the pair again -> D2. (D2-D1)/dZ is the parallax per metre of
    Z, measured on the instrument (direction, sign and scale, no hidden constants); solve for the zero.
 3. move there, measure with a larger tilt (+-3 deg) for precision, correct along the measured direction.
 Then tilt back to 0, objective back to its start focus, magnification and intensity back.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set the stage Z to the eucentric height by measuring the image parallax of a stage tilt pair.",
         "parameters": {"mag": 46000, "exposure": 2.0, "size": 512, "lens_defocus_um": -30.0,
                        "alpha1_deg": 0.12, "alpha2_deg": 3.0}}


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
    """Shift (rows, cols) of b relative to a, and a peak-quality number (peak / rms of the correlation map)."""
    A, B = _prep(a), _prep(b)
    sh, _, _ = phase_cross_correlation(A, B, upsample_factor=20, normalization=None)
    cc = np.abs(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B))))
    q = float(cc.max() / (cc.std() + 1e-12))
    return np.array(sh, dtype=float), q


def _tilt(m, a_rad):
    m.specimen.stage.absolute_move(StagePosition(a=float(a_rad)))
    return float(m.specimen.stage.position.a)


def _pair(m, alpha, size, exposure):
    """Images at -alpha and +alpha; returns (shift vector in px, sin difference, quality, pixel size)."""
    t = time.time()
    a1 = _tilt(m, -alpha)
    im1, px = _acq(m, size, exposure)
    a2 = _tilt(m, alpha)
    im2, _ = _acq(m, size, exposure)
    sh, q = _shift(im1, im2)
    _log(f"  pair alpha={math.degrees(alpha):.2f} took {time.time()-t:.1f}s")
    return sh, math.sin(a2) - math.sin(a1), q, px


def _setz(m, z):
    m.specimen.stage.absolute_move(StagePosition(z=float(z)))


def run(microscope, mag=46000, exposure=2.0, size=512, lens_defocus_um=-30.0, alpha1_deg=0.12, alpha2_deg=3.0):
    m = microscope
    t0 = time.time()
    o = m.optics
    st = m.specimen.stage
    mag0, int0, df0 = o.magnification.value, o.intensity, o.focusing.tem.defocus
    z0 = float(st.position.z)
    zbest = z0
    out = {"z_start_m": z0}
    try:
        mags = list(o.magnification.available_values)
        o.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
        o.intensity = int0 + 0.4                      # spread the beam so it fills the field
        o.focusing.tem.defocus = lens_defocus_um * 1e-6
        a1 = math.radians(alpha1_deg)
        a2 = math.radians(alpha2_deg)

        # 1. coarse pair at the start height
        D1, s1, q1, px = _pair(m, a1, size, exposure)
        e_est = float(np.hypot(*D1)) * px / s1
        _log(f"pair1 z={z0*1e6:.2f}um D={D1} q={q1:.1f} sin={s1:.5f} |e|~{e_est*1e6:.2f}um")
        dz = max(0.5 * e_est, 3e-6)
        # 2. move by the estimate (sign guessed) and measure again -> calibration of direction and sign
        z1 = z0 + dz
        _setz(m, z1)
        D2, s2, q2, _ = _pair(m, a1, size, exposure)
        _log(f"pair2 z={z1*1e6:.2f}um D={D2} q={q2:.1f}")
        k = (D2 * s1 / s2 - D1) / dz                   # px per metre of Z at the tilt sin difference s1
        kk = float(k @ k)
        zc = z0 - float(D1 @ k) / kk
        kphys = s1 / px
        _log(f"k={k} |k|={math.sqrt(kk):.4g} px/m  physics {kphys:.4g}  -> z={zc*1e6:.2f}um")
        zbest = zc
        _setz(m, zc)
        # 3. fine pair with a larger tilt
        khat = k / math.sqrt(kk)
        D3, s3, q3, _ = _pair(m, a2, size, exposure)
        scale = math.sqrt(kk) * s3 / s1                # px per metre at the large tilt
        e3 = float(D3 @ khat) / scale
        perp = float(D3[0] * khat[1] - D3[1] * khat[0])
        _log(f"pair3 D={D3} q={q3:.1f} along={D3 @ khat:.2f}px perp={perp:.2f}px  e={e3*1e6:.3f}um")
        zbest = zc - e3
        out.update(z_coarse_m=zc, e_fine_m=e3, k_px_per_m=[float(x) for x in k], k_physics=kphys,
                   quality=[q1, q2, q3])
    except Exception as ex:                            # keep the best estimate, never stop with an error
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
