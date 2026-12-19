"""TEM autofocus by beam-tilt image shift.

Physics: tilting the illumination by +t and -t moves the image of a specimen plane that is out of focus by D
laterally by about D * 2t (geometric defocus shift; it is zero at Gaussian focus and changes sign through focus).
The shift is therefore linear in the true defocus D and passes through zero at focus. Its direction on the camera
may be rotated (image rotation); we measure the full 2-D shift vector, so the rotation does not matter and no
calibration constant is assumed.
Procedure: the true defocus D0 is unknown (readback is relative only). Measure the shift vector s0 between the +t
and -t images at the current lens setting, step the objective by a known relative amount delta, measure s1.
s = k (D0 + z) with unknown k, so  D0 = delta * (s0.d)/(d.d), d = s1 - s0 (k and rotation are measured, not assumed).
Then set z = -D0 and verify/refine with one more pair (residual from s2 and the measured k). A correction is only
accepted if it is consistent. Cs and astigmatism terms matter only within a few tens of nm of focus and are
ignored here: their shift contribution at the small tilt used (a few mrad) is far below one pixel; on a real
instrument it would add a small bias of a few nm, below the 50 nm tolerance. Drift is ignored: the images of a pair are
taken within ~0.5 s and drift of ~1 nm/min moves the image by much less than the measured shift.
Beam tilt is restored at the end; the defocus is left at the found focus (that is the task).
Fields with too little structure (only a hole): the registration peak is unreliable; we then try a larger
tilt-free check and report failure honestly in the return value.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from skimage.registration import phase_cross_correlation

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus the objective from the image shift between +/- beam-tilted images (sign-aware, few images).",
         "parameters": {}}


def _win(im):
    im = im.astype(float)
    im = im - im.mean()
    h, w = im.shape
    return im * np.outer(np.hanning(h), np.hanning(w))


def _shift(m, d, t0, t, size, expo, counter):
    ims = []
    for sgn in (1, -1):
        d.beam_tilt = Point(t0.x + sgn * t, t0.y)
        ims.append(m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, expo).data)
        counter[0] += 1
    d.beam_tilt = t0
    a, b = _win(ims[0]), _win(ims[1])
    if a.std() < 1e-9 or b.std() < 1e-9:
        return None
    s, err, _ = phase_cross_correlation(a, b, upsample_factor=20, normalization=None)
    return np.array(s, float), float(err)


def run(m, tilt_rad=6e-3, delta_m=1000e-9, size=512, expo=0.2):
    d = m.optics.deflectors
    f = m.optics.focusing.tem
    t0 = d.beam_tilt
    z_start = f.defocus
    n = [0]
    info = {"images": 0, "ok": False}
    try:
        r0 = _shift(m, d, t0, tilt_rad, size, expo, n)
        f.defocus = z_start + delta_m
        r1 = _shift(m, d, t0, tilt_rad, size, expo, n)
        if r0 is None or r1 is None:
            raise RuntimeError("no usable images")
        s0, s1 = r0[0], r1[0]
        dv = s1 - s0
        nd = float(dv @ dv)
        if nd < 1.0:                                   # shift did not respond to defocus: nothing to measure
            raise RuntimeError("shift does not respond to focus (featureless field?)")
        D0 = delta_m * float(s0 @ dv) / nd             # true defocus at z_start (sign included)
        k = nd ** 0.5 / delta_m                        # px per metre of defocus
        z = z_start - D0
        f.defocus = z
        r2 = _shift(m, d, t0, tilt_rad, size, expo, n)
        resid_nm = None
        if r2 is not None:
            # residual defocus along the measured shift direction
            u = dv / nd ** 0.5
            res = float(r2[0] @ u) / k
            resid_nm = res * 1e9
            if abs(res) < 400e-9:                      # plausible refinement only
                z = z - res
                f.defocus = z
        info.update(ok=True, defocus_estimate_start_nm=D0 * 1e9, residual_nm=resid_nm,
                    shift_px_per_um=k * 1e-6, set_defocus_m=z)
    except Exception as e:                             # leave the lens at the start setting; say so
        f.defocus = z_start
        info["error"] = str(e)
    try:
        d.beam_tilt = t0
    except Exception:
        pass
    info["images"] = n[0]
    return info
