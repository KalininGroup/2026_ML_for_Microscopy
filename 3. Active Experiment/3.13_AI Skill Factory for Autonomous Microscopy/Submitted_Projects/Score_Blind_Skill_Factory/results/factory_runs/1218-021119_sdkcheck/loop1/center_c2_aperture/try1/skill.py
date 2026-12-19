"""Centre the C2 aperture by making the beam stop moving when the C2 intensity changes.

Physics: the beam sits on the C2 lens axis. An off-centre C2 aperture decentres the beam and, because the
lens excitation changes where the beam crosses the aperture plane, the beam centre in the image walks sideways
when the intensity (C2 current) is changed. When the aperture is centred, the beam spreads concentrically.

Procedure (nothing taken from ground truth, all constants measured here):
1. Take a small image at intensity I0+0.03 and at I0+0.07 (both spread beams, edge inside the field, so the
   centroid is not biased by the bright crossover core or by clipping at the field edge; the pair was chosen
   by testing a few pairs on the twin: a pair touching the crossover or filling the field left a bias); D = (centroid2 - centroid1) in pixels is the
   beam walk. The beam centroid is the centroid of pixels above half of the (smoothed) image maximum.
2. Measure the response of D to aperture motion by moving the C2 aperture by a small step in x and in y
   (2 extra image pairs) -> 2x2 Jacobian J (pixels per metre). This also absorbs image rotation and
   magnification and works for any pixel size.
3. Solve J * dp = -D and move the aperture; re-measure; update J with a Broyden step; repeat (max 4 rounds)
   until |D| is below a sub-pixel threshold.
The aperture is never retracted. Intensity is restored at the end. Beam tilt / shift / magnification are not touched.
Ignored: lens hysteresis and drift (small over the ~10 s a run takes; they would show up as non-convergence,
which is reported in the return value).
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture so the beam does not walk when the intensity changes.",
         "parameters": {"d_intensity": 0.04, "i1_offset": 0.03, "step_m": 4e-6, "tol_px": 0.25, "size": 256, "exposure": 0.2}}


def _centroid(a):
    a = np.asarray(a, float)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.9)
    mask = a > lo + 0.5 * (hi - lo)
    if mask.sum() < 5:
        mask = a > lo + 0.3 * (hi - lo)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([a.shape[1] / 2.0, a.shape[0] / 2.0])
    return np.array([xs.mean(), ys.mean()])


def run(microscope, **params):
    m = microscope
    dI = params.get("d_intensity", 0.04)
    a0 = params.get("i1_offset", 0.03)
    step = params.get("step_m", 4e-6)
    tol = params.get("tol_px", 0.25)
    size = params.get("size", 256)
    expo = params.get("exposure", 0.2)
    out = {"images": 0, "history_px": [], "converged": False}
    try:
        ap = m.optics.aperture_mechanisms.C2
        I0 = m.optics.intensity
        n_img = [0]

        def grab():
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, expo)
            n_img[0] += 1
            return _centroid(im.data)

        def walk():
            m.optics.intensity = I0 + a0
            c1 = grab()
            m.optics.intensity = I0 + a0 + dI
            c2 = grab()
            m.optics.intensity = I0
            return c2 - c1

        p0 = ap.position
        pos = np.array([p0.x, p0.y], float)
        D = walk()
        out["history_px"].append([float(D[0]), float(D[1])])
        if np.hypot(*D) > tol:
            J = np.zeros((2, 2))
            for j in range(2):
                q = pos.copy()
                q[j] += step
                ap.position = Point(q[0], q[1])
                Dj = walk()
                J[:, j] = (Dj - D) / step
            if abs(np.linalg.det(J)) < 1e-12 or not np.all(np.isfinite(J)):
                ap.position = Point(pos[0], pos[1])
                out["error"] = "singular response"
            else:
                # state: the aperture is now at pos + step*e_y with walk Dj
                pos = pos + np.array([0.0, step])
                D = Dj
                out["history_px"].append([float(D[0]), float(D[1])])
                for _ in range(4):
                    dp = -np.linalg.solve(J, D)
                    lim = 30e-6
                    n = np.hypot(*dp)
                    if n > lim:
                        dp *= lim / n
                    pos = pos + dp
                    ap.position = Point(pos[0], pos[1])
                    Dn = walk()
                    out["history_px"].append([float(Dn[0]), float(Dn[1])])
                    if np.hypot(*Dn) <= tol:
                        D = Dn
                        out["converged"] = True
                        break
                    dD = Dn - D
                    if np.hypot(*dp) > 0:
                        J = J + np.outer(dD - J @ dp, dp) / (dp @ dp)
                    D = Dn
                    if abs(np.linalg.det(J)) < 1e-12:
                        break
        else:
            out["converged"] = True
        out["jacobian_px_per_um"] = None if "J" not in dir() else (J * 1e-6).tolist()
        out["final_walk_px"] = [float(D[0]), float(D[1])]
        out["aperture_position_m"] = [float(ap.position.x), float(ap.position.y)]
        out["images"] = n_img[0]
        m.optics.intensity = I0
    except Exception as e:
        out["error"] = repr(e)
    return out
