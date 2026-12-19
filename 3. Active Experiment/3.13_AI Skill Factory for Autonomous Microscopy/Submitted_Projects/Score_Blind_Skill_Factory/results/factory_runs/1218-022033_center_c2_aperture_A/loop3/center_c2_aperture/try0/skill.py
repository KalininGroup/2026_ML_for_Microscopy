"""Centre the C2 aperture: the beam must not move on the camera when C2 intensity changes.

Physics: with the beam on the C2 lens axis, an off-centre aperture makes the beam
centre move sideways when the C2 intensity is changed; the shift is proportional to
the aperture offset times the intensity change. Besides that signal, the measured
centroid shift contains a small offset that does not depend on the aperture and does
not scale with the intensity span dI (centroid of a disc, small intensity-dependent
beam walk). So the zero of the shift for an intensity pair is biased by b / dI.
Hence the zeros found with two pairs of different span lie on a straight line in
1/dI, and extrapolating to 1/dI -> 0 removes the bias (only measurements are used).
Assumption: the bias is aperture independent; this is checked by the final
verification triple (remaining move must be below tol, else status is not 'done').
Intensity offsets are fractions of the intensity range and are shrunk automatically
if the beam clips the frame; Cs, drift and hysteresis are not modelled (drift over
~1 s of acquisition is far below the 0.1 um aperture step resolution).

Procedure:
1. Take three intensities A < B < C around the start value (beam fully in frame);
   pairs A-C (wide) and A-B (narrow).
2. Measure the beam centroid (50 % threshold disc) at A, B, C for the start aperture
   position and for two probe positions (x and y). Each pair's shift d is an affine
   function of the aperture position, so this gives both Jacobians (measured at run
   time).
3. Solve the zero of each pair, extrapolate in 1/dI, move the aperture there.
4. Measure again (3 images), refit the offsets of the affine maps, repeat the
   extrapolation once more if the step is still larger than ~0.1 um.
The aperture is never retracted; the intensity is restored at the end.
"""
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the beam does not shift when C2 intensity changes.",
         "parameters": {"probe_step_m": 3e-6, "n_pix": 256, "exposure_s": 0.1, "tol_m": 1.5e-7}}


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
    edge = bool(w[0].any() or w[-1].any() or w[:, 0].any() or w[:, -1].any())
    return np.array([xs.mean(), ys.mean()]), edge


def _triple(m, Is, n, t, info):
    """Centroids at the three intensities; None if a beam is lost."""
    out = []
    for I in Is:
        m.optics.intensity = I
        r = _beam(m, n, t)
        info["n_images"] += 1
        if r is None:
            return None, False
        out.append(r)
    return [r[0] for r in out], any(r[1] for r in out)


def _ds(c):
    return c[2] - c[0], c[1] - c[0]   # wide pair A-C, narrow pair A-B


def run(microscope, **params):
    m = microscope
    step = float(params.get("probe_step_m", 3e-6))
    n = int(params.get("n_pix", 256))
    t = float(params.get("exposure_s", 0.1))
    tol = float(params.get("tol_m", 1.5e-7))
    ap = m.optics.aperture_mechanisms.C2
    I_start = m.optics.intensity
    p_start = ap.position
    info = {"n_images": 0, "status": "started", "intensity_start": I_start,
            "aperture_start_m": [p_start.x, p_start.y]}
    try:
        x0, y0 = p_start.x, p_start.y
        p0 = np.array([x0, y0])
        # choose intensities (shrink the span about the crossover if the beam is clipped)
        scale = 1.0
        c = None
        for _ in range(4):
            Is = [I_start + 0.02 + scale * (o - 0.02) for o in (-0.012, 0.036, 0.06)]
            c, edge = _triple(m, Is, n, t, info)
            if c is not None and not edge:
                break
            scale *= 0.75
        if c is None:
            info["status"] = "no usable beam"
            return info
        info["intensities"] = Is
        dI_w = Is[2] - Is[0]
        dI_n = Is[1] - Is[0]
        # affine maps d(p) = d_ref + J (p - p_ref) for both pairs
        dw0, dn0 = _ds(c)
        Jw, Jn = [], []
        for k in range(2):
            q = p0.copy()
            q[k] += step
            ap.position = Point(float(q[0]), float(q[1]))
            ck, _ = _triple(m, Is, n, t, info)
            if ck is None:
                ap.position = Point(x0, y0)
                info["status"] = "probe failed"
                return info
            dwk, dnk = _ds(ck)
            Jw.append((dwk - dw0) / step)
            Jn.append((dnk - dn0) / step)
        Jw = np.array(Jw).T
        Jn = np.array(Jn).T
        info["jacobian_wide_px_per_um"] = (Jw * 1e-6).tolist()
        if min(abs(np.linalg.det(Jw)), abs(np.linalg.det(Jn))) < 1e-12 or \
                max(np.linalg.cond(Jw), np.linalg.cond(Jn)) > 50:
            ap.position = Point(x0, y0)
            info["status"] = "ill-conditioned jacobian"
            return info
        # offsets of the affine maps: d(p) = Jw (p - zw), d_n(p) = Jn (p - zn)
        zw = p0 - np.linalg.solve(Jw, dw0)
        zn = p0 - np.linalg.solve(Jn, dn0)
        w1, w2 = 1.0 / dI_w, 1.0 / dI_n
        cur = p0 + np.array([0.0, step])
        converged = False
        move = None
        for it in range(4):
            target = zw + (zw - zn) * w1 / (w2 - w1)   # zero at 1/dI -> 0
            info["target_um"] = (target * 1e6).tolist()
            move = float(np.linalg.norm(target - cur))
            if it > 0 and move < tol:
                converged = True
                break
            if it == 3:
                break
            ap.position = Point(float(target[0]), float(target[1]))
            cur = target
            ck, _ = _triple(m, Is, n, t, info)   # also serves as the final check
            if ck is None:
                info["status"] = "lost beam during verification"
                info["aperture_end_m"] = [float(cur[0]), float(cur[1])]
                return info
            dwk, dnk = _ds(ck)
            zw = cur - np.linalg.solve(Jw, dwk)
            zn = cur - np.linalg.solve(Jn, dnk)
            info["residual_wide_px"] = dwk.tolist()
        info["remaining_move_um"] = None if move is None else move * 1e6
        info["status"] = "done" if converged else "not converged"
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
