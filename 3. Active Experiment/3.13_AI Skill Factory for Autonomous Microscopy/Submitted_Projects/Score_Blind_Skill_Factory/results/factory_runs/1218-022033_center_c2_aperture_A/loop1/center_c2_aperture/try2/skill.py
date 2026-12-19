"""Centre the C2 aperture by the "beam does not move with intensity" criterion.

Physics: with the beam on the C2 lens axis, an off-centre C2 aperture makes the
beam centre on the camera shift sideways when the C2 intensity is changed. The
shift is proportional to (I - I_crossover) times the aperture offset, so it
changes sign at the beam crossover (the smallest spot, near start+0.02). Earlier
tries used one intensity on each side of the crossover; the tiny spot there and
the sign flip made the zero of the measured shift differ by ~0.5 um from the true
centre (residual ~0.025 after a perfect-looking convergence). Here both
intensities are on the SPREAD side (start+0.04 and about start+0.075), where the
beam is a clean disc and the beam centre moves linearly with intensity.

Procedure:
1. Choose two spread-side intensities where the whole beam is inside the frame.
2. d = c(I_b) - c(I_a) (pixels) from the thresholded-disc centroid.
3. Calibrate the 2x2 Jacobian dd/d(aperture) with two small probe moves
   (rotation / scale are measured at run time, not assumed).
4. Newton steps to d = 0 with a Broyden update of J after every move; stop when
   |d| is below a small tolerance (about 0.1 px).
The aperture is never retracted; the intensity is restored at the end.
"""
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the beam does not shift when C2 intensity changes.",
         "parameters": {"probe_step_m": 3e-6, "n_pix": 256, "exposure_s": 0.1, "tol_px": 0.12}}


def _beam(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    a = np.asarray(img.data, dtype=float)
    lo, hi = np.percentile(a, 2), a.max()
    if hi <= lo:
        return None
    w = a > lo + 0.5 * (hi - lo)
    ys, xs = np.nonzero(w)
    if xs.size < 20:
        return None
    frac = xs.size / a.size
    edge = bool(w[0].any() or w[-1].any() or w[:, 0].any() or w[:, -1].any())
    return np.array([xs.mean(), ys.mean()]), frac, edge


def _pick(m, I_start, off, n, t, info, max_frac):
    """Intensity I_start+off (spread side) with the beam fully in view and not too large."""
    for _ in range(5):
        m.optics.intensity = I_start + off
        r = _beam(m, n, t)
        info["n_images"] += 1
        if r is not None and r[1] < max_frac and not r[2]:
            return I_start + off, r[0]
        off = 0.04 + (off - 0.04) * 0.6
    return None, None


def _shift(m, I1, I2, n, t, info):
    out = []
    for I in (I1, I2):
        m.optics.intensity = I
        r = _beam(m, n, t)
        info["n_images"] += 1
        if r is None:
            return None
        out.append(r[0])
    return out[1] - out[0]


def run(microscope, **params):
    m = microscope
    step = float(params.get("probe_step_m", 3e-6))
    n = int(params.get("n_pix", 256))
    t = float(params.get("exposure_s", 0.1))
    tol = float(params.get("tol_px", 0.12))
    ap = m.optics.aperture_mechanisms.C2
    I_start = m.optics.intensity
    p_start = ap.position
    info = {"n_images": 0, "status": "started", "intensity_start": I_start,
            "aperture_start_m": [p_start.x, p_start.y]}
    try:
        I1, c1 = _pick(m, I_start, 0.04, n, t, info, 0.2)
        I2, c2 = _pick(m, I_start, 0.08, n, t, info, 0.6)
        if I1 is None or I2 is None or I2 <= I1:
            info["status"] = "no usable beam"
            return info
        d0 = c2 - c1
        info["intensities"] = [I1, I2]
        info["d0_px"] = d0.tolist()
        x0, y0 = p_start.x, p_start.y
        cols = []
        for dx, dy in ((step, 0.0), (0.0, step)):
            ap.position = Point(x0 + dx, y0 + dy)
            d = _shift(m, I1, I2, n, t, info)
            if d is None:
                ap.position = Point(x0, y0)
                info["status"] = "probe failed"
                return info
            cols.append((d - d0) / step)
        J = np.array(cols).T  # pixels per metre
        info["jacobian_px_per_um"] = (J * 1e-6).tolist()
        if abs(np.linalg.det(J)) < 1e-12 or np.linalg.cond(J) > 50:
            ap.position = Point(x0, y0)
            info["status"] = "ill-conditioned jacobian"
            return info
        # at the y-probe position the shift is known from the probe (last d)
        cur = np.array([x0, y0 + step])
        d = d0 + J @ (cur - np.array([x0, y0]))
        for it in range(5):
            target = cur - np.linalg.solve(J, d)
            ap.position = Point(float(target[0]), float(target[1]))
            dn = _shift(m, I1, I2, n, t, info)
            if dn is None:
                cur = target
                break
            # Broyden update of the Jacobian
            s = target - cur
            J = J + np.outer(dn - d - J @ s, s) / float(s @ s)
            cur, d = target, dn
            info["residual_px"] = d.tolist()
            if np.linalg.norm(d) < tol:
                break
            if abs(np.linalg.det(J)) < 1e-12 or np.linalg.cond(J) > 50:
                break
        info["status"] = "done"
        info["aperture_end_m"] = [float(cur[0]), float(cur[1])]
        return info
    except Exception as e:
        info["status"] = "error: %r" % (e,)
        return info
    finally:
        try:
            m.optics.intensity = I_start
        except Exception:
            pass
