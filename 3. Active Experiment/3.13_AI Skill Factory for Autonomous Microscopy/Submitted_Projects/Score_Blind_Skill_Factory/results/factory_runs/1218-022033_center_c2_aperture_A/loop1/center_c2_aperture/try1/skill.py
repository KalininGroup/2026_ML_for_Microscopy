"""Centre the C2 aperture by the "beam does not move with intensity" criterion.

Physics: with the beam on the C2 lens axis, an off-centre C2 aperture makes the
beam centre on the camera shift sideways when the C2 intensity is changed
(converged vs spread). The shift d = c(I_spread) - c(I_converged) is, to first
order, linear in the aperture offset and zero when the aperture is centred.
Ignored: hysteresis/drift of the lens (small over seconds, and the linear model
is re-measured after every move, so slow errors are corrected too).

Procedure:
1. Pick two intensities around the start value (converged and spread) at which
   the whole beam edge is inside the field of view (shrinks the step if the
   beam fills or is cut by the frame).
2. d0 = beam-centre difference between the two intensities (pixels).
3. Probe: move the aperture by a small step along x, then y, measure d again;
   the columns of the 2x2 Jacobian J = dd/d(aperture) come from the images
   (so rotation / scale / voltage are calibrated at run time).
4. Solve J * delta = -d0 and move the aperture; verify; refine once or twice
   with the same Jacobian if |d| is still above the noise floor.
The aperture is never retracted; intensity is restored at the end.
"""
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the beam does not shift when C2 intensity changes.",
         "parameters": {"probe_step_m": 3e-6, "n_pix": 256, "exposure_s": 0.1, "tol_px": 0.5}}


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


def _pick(m, I_start, off, n, t, info, max_frac=0.3):
    """Intensity I_start+off at which the beam is fully in view and not larger than max_frac of the frame."""
    for _ in range(5):
        m.optics.intensity = I_start + off
        r = _beam(m, n, t)
        info["n_images"] += 1
        if r is not None and r[1] < max_frac and not r[2]:
            return I_start + off, r[0]
        off *= 0.6
    return None, None


def _shift(m, I1, I2, n, t):
    """Beam centre at I2 minus at I1 in pixels; None if a beam is not usable."""
    out = []
    for I in (I1, I2):
        m.optics.intensity = I
        r = _beam(m, n, t)
        if r is None:
            return None, False
        out.append(r)
    ok = not (out[0][2] or out[1][2])
    return out[1][0] - out[0][0], ok


def run(microscope, **params):
    m = microscope
    step = float(params.get("probe_step_m", 3e-6))
    n = int(params.get("n_pix", 256))
    t = float(params.get("exposure_s", 0.1))
    tol = float(params.get("tol_px", 0.5))
    ap = m.optics.aperture_mechanisms.C2
    I_start = m.optics.intensity
    p_start = ap.position
    info = {"n_images": 0, "status": "started", "intensity_start": I_start,
            "aperture_start_m": [p_start.x, p_start.y]}
    try:
        # choose intensities: converged below / spread above start, both fully in view
        I1, c1 = _pick(m, I_start, -0.02, n, t, info)
        I2, c2 = _pick(m, I_start, 0.06, n, t, info)
        if I1 is None or I2 is None:
            info["status"] = "no usable beam"
            return info
        d0 = c2 - c1
        info["intensities"] = [I1, I2]
        info["d0_px"] = d0.tolist()
        x0, y0 = p_start.x, p_start.y
        # Jacobian from two probes
        cols = []
        for dx, dy in ((step, 0.0), (0.0, step)):
            ap.position = Point(x0 + dx, y0 + dy)
            d, _ = _shift(m, I1, I2, n, t)
            info["n_images"] += 2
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
        pos = np.array([x0, y0])
        d = d0
        cur = np.array([x0 + 0.0, y0 + step])  # currently at the y-probe position
        for it in range(3):
            delta = -np.linalg.solve(J, d)
            # d at current position is unknown for it==0: use the model d(cur) = d0 + J (cur-pos)
            if it == 0:
                target = pos + delta
            else:
                target = cur + delta
            ap.position = Point(float(target[0]), float(target[1]))
            cur = target
            d, _ = _shift(m, I1, I2, n, t)
            info["n_images"] += 2
            info["residual_px"] = d.tolist() if d is not None else None
            if d is None or np.linalg.norm(d) < tol:
                break
        info["status"] = "done"
        info["aperture_end_m"] = [float(cur[0]), float(cur[1])]
        return info
    except Exception as e:  # leave the instrument as measured
        info["status"] = "error: %r" % (e,)
        return info
    finally:
        try:
            m.optics.intensity = I_start
        except Exception:
            pass
