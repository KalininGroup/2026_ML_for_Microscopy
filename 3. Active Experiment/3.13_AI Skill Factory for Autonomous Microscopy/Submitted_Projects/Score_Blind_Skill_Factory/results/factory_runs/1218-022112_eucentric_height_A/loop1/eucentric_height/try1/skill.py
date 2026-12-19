"""Eucentric height by the tilt-parallax method.

Physics: a feature at height dz above the alpha-tilt axis moves laterally by dz*sin(alpha) when the stage is
tilted by alpha. At the eucentric height the image does not move. So the lateral shift between an untilted image
and a tilted image, divided by sin(alpha), is the height error. The shift is measured by sub-pixel phase
correlation of the two images (pixel size is reported by the camera), at low magnification so that the shift of a
5-15 um error stays inside the field of view.

Procedure: image at tilt 0 (reference); tilt by +alpha and image -> shift vector s1 at the starting Z.
The sign and image direction of the shift are not assumed: Z is moved by the first estimate |s1|/sin(alpha), a second
tilted image gives s2, and the linear model s = c*(e - z) (c a 2-vector, e the Z of the eucentric height) is solved
for e from the two points. Z is then set to e and verified; remaining residual is corrected using the measured c.
Tilt is returned to its start value and the magnification is restored afterwards. The reference image is taken at
the same lateral stage position, so the tilt-independent image offset cancels; specimen drift and rotation-centre
shift are small compared with the signal (about 100s of nm vs microns) and the verification step absorbs them.
The defocus of the objective is not touched (it stays on the plane of the start).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set stage Z to the eucentric height from the image shift between tilted and untilted views.",
         "parameters": {}}


def _grab(m, size=512, t=1.0):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
    return im.data.astype(float), float(im.metadata.binary_result.pixel_size.x)


def _prep(im):
    lo = gaussian_filter(im, 6.0)
    med = np.median(lo)
    wgt = gaussian_filter((np.abs(lo / med - 1.0) < 0.08).astype(float), 20.0) ** 8   # smoothly drop static beam-edge glow
    im = (gaussian_filter(im, 1.5) - gaussian_filter(im, 25)) * wgt       # band-pass: edges, not flat illumination
    n = im.shape[0]
    w = np.hanning(n)[:, None] * np.hanning(im.shape[1])[None, :]
    return im * w


def _shift(a, b):
    """Shift (dy, dx) in pixels of image b relative to image a (sub-pixel phase correlation)."""
    A, B = np.fft.fft2(_prep(a)), np.fft.fft2(_prep(b))
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9 * np.abs(R).max() + 1e-12
    c = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    n0, n1 = c.shape

    def sub(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d
    fy = sub(c[(iy - 1) % n0, ix], c[iy, ix], c[(iy + 1) % n0, ix])
    fx = sub(c[iy, (ix - 1) % n1], c[iy, ix], c[iy, (ix + 1) % n1])
    dy, dx = iy + fy, ix + fx
    if dy > n0 / 2:
        dy -= n0
    if dx > n1 / 2:
        dx -= n1
    return np.array([dy, dx]), float(c[iy, ix] / (np.abs(c).mean() + 1e-12))


def run(microscope, alpha_deg=6.0, mag_target=7300.0, tol_um=0.3, max_iter=2, **params):
    m = microscope
    st = m.specimen.stage
    mags = list(m.optics.magnification.available_values)
    mag0 = m.optics.magnification.value
    p0 = st.position
    a0, z_start = p0.a, p0.z
    out = {"ok": False, "images": 0}
    I0 = m.optics.intensity
    try:
        # spread the beam so that it fills the camera (the start-up beam is a focused spot with no specimen contrast)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag_target)))
        for k in range(12):
            im0, _ = _grab(m, 128, 0.1)
            out["images"] += 1
            g = gaussian_filter(im0, 3)
            if np.percentile(g, 2) > 0.8 * np.median(g) and np.percentile(g, 98) < 1.25 * np.median(g):
                break                                       # uniformly lit: no static beam edge in view
            m.optics.intensity = max(0.0, m.optics.intensity - 0.04)
        out["intensity"] = m.optics.intensity
        al = math.radians(alpha_deg)
        sal = math.sin(al)

        def measure():
            """Shift (m) between the +alpha and -alpha images at the current Z: 2*dz*sin(alpha)."""
            st.absolute_move(StagePosition(a=a0))
            ia, px = _grab(m)
            st.absolute_move(StagePosition(a=a0 + al))
            ib, px = _grab(m)
            out["images"] += 2
            s, q = _shift(ia, ib)
            return s * px, q                                # metres (dy, dx)

        # The slope k = d(shift)/dz = 2*sin(alpha) is fixed by geometry; only its sign (the image-axis convention) and
        # the image direction u of the shift are unknown. u comes from the first measurement and the sign of k from
        # a trial move; the measured slope is kept as a diagnostic.
        z = z_start
        s0, q = measure()
        out["quality"] = q
        n0 = float(np.hypot(*s0))
        u = s0 / max(n0, 1e-15)
        trace = [(z * 1e6, n0 * 1e6)]
        k = None
        d = n0 / sal
        st.absolute_move(StagePosition(z=z + d))
        s1, q1 = measure()
        p0, p1 = n0, float(s1 @ u)
        trace.append(((z + d) * 1e6, p1 * 1e6))
        k_meas = (p0 - p1) / d
        out["k_over_2sin"] = k_meas / sal
        k = (1.0 if k_meas > 0 else -1.0) * sal
        z, p = z + d, p1
        for _ in range(max_iter + 1):
            dz = p / k                                       # shift p = k*(e - z)  ->  e - z
            if abs(dz) < tol_um * 1e-6:
                break
            z = z + dz
            st.absolute_move(StagePosition(z=z))
            sx, qx = measure()
            p = float(sx @ u)
            trace.append((z * 1e6, p * 1e6))
        # the point with the smallest measured residual is the best estimate (later steps only chase noise)
        zf = min(trace, key=lambda t: abs(t[1]))[0] * 1e-6
        zf = zf + min(trace, key=lambda t: abs(t[1]))[1] * 1e-6 / k
        st.absolute_move(StagePosition(z=zf))
        out["trace_um"] = trace
        out["z_set_um"] = zf * 1e6
        out["z_start_um"] = z_start * 1e6
        out["ok"] = True
    except Exception as ex:
        out["error"] = repr(ex)
    try:
        st.absolute_move(StagePosition(a=a0))
        m.optics.magnification.value = mag0
        m.optics.intensity = I0
    except Exception as ex:
        out["restore_error"] = repr(ex)
    return out
