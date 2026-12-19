"""center_c2_aperture: C2 aperture centring by "the beam must not walk when the C2 lens (intensity) is changed".

Physics
-------
The C2 lens focuses the beam on a crossover; between the converged side (low intensity) and the spread side (high
intensity) the beam disc shrinks to a point and grows again, its radius ~ k*|I - Ic|.  If the C2 aperture is off the lens
axis by e = a - a*, the disc centre is displaced from the optical axis by  F(I)*e  where F(I) is proportional to
(I - Ic) (the aperture sits off axis, so the ray bundle that it cuts is tilted by an amount that changes sign at the
crossover).  So the disc centre WALKS linearly with intensity when e != 0, and does not walk when e = 0 (the beam is on
the C2 lens axis in this task).  The displacement between two intensities,

    D(a) = centre(I_hi; a) - centre(I_lo; a)        (2-vector, camera pixels)

is therefore linear in the aperture position a:  D(a) = D(a0) + J (a - a0), and the centred aperture is D = 0.
Nothing about the image orientation, mirror, pixel size or gain is assumed: J (2x2, px per um of aperture travel) is
measured by two small test moves of the aperture (x, then y).

Procedure (11 small scan frames + 8-12 measurement frames, ~5 s on the twin)
1. Coarse intensity scan (small frames) to find intensities where the beam disc is fully inside the field, away from
   the crossover (disc radius 10-33 % of the field); choose the lowest and highest such intensity -> I_lo, I_hi
   (largest lever arm, F(I_hi)-F(I_lo) is proportional to I_hi-I_lo).
2. D(a0) at the start position.
3. Test moves in x and y of the aperture (3 um, enlarged automatically if the response is too weak) -> J.
4. a1 = a0 - J^-1 D(a0); then measure D again at the new position and repeat the correction (same J) until the
   estimated residual J^-1 D is below 0.08 um (max 3 corrections).
5. Restore the intensity.  The aperture stays in (never retracted); magnification, beam shift/tilt and stage are not
   touched.

Approximations / limits
-----------------------
* Linearity of D in a (checked in the twin; a real aperture drive has backlash of order 1 um, which is why the loop
  verifies the final position instead of trusting the computed move).
* Lens hysteresis of C2 (measured in the twin: the disc centre jumps by ~1.6 px depending on the direction of the last
  intensity move, independent of the step size; it equals 0.7 um of apparent aperture offset = metric 0.034, i.e. it
  alone would fail the task).  Both frames of every D are therefore taken after an upward intensity move
  (I_lo - 0.02 -> I_lo -> I_hi), so the hysteresis shift is identical in both and cancels.  On a real lens the shift
  could depend on the size of the swing; the run-in is always the same, so it is still common to both frames.
* Beam drift during the ~4 s run (a few nm) is negligible compared with the 1 px = 6 nm centroid precision here.
* The return value reports the measured quantities (start/final aperture offset estimate in um, J, the intensities,
  the number of frames); ok=False with the reason when the beam could not be measured.
"""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: find the aperture position at which the beam centre does not walk "
                        "when the C2 lens (intensity) is changed; Jacobian measured by test moves of the aperture.",
         "parameters": {"probe_um": 3.0, "tol_um": 0.08, "max_corrections": 3}}

SIZE, EXPO = 512, 0.2          # measurement frames
SCAN_SIZE, SCAN_EXPO = 256, 0.05   # coarse intensity scan frames
RUN_IN = 0.02                  # intensity run-in below I_lo, so both frames are reached by an upward lens move


# ---------------------------------------------------------------------------------------------------- beam analysis
def _beam(d):
    """Analyse a frame: flat-topped bright disc on a dark background.
    state: ok | clipped (touches the border) | flood (field fully lit) | none (no visible disc)."""
    hi = float(np.percentile(d, 99.5))
    lo = float(np.percentile(d, 1.0))
    n_px = d.shape[0]
    if hi <= 0 or lo > 0.3 * hi:
        return {"state": "flood"}
    mask = d > lo + 0.5 * (hi - lo)
    lab, n = ndi.label(mask)
    if n == 0:
        return {"state": "none"}
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    mask = lab == k
    if mask.sum() < (0.01 * n_px) ** 2 * np.pi:       # disc radius below 1 % of the field
        return {"state": "none"}
    mask = ndi.binary_fill_holes(mask)
    border = mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    plat = float(np.median(d[mask]))
    reg = ndi.binary_dilation(mask, iterations=4)
    w = np.clip((d - lo) / max(plat - lo, 1e-9), 0.0, 1.0) * reg      # partial-coverage weights: sub-pixel centroid
    s = w.sum()
    ys, xs = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    return {"state": "clipped" if border else "ok", "cx": float((w * xs).sum() / s) / n_px,
            "cy": float((w * ys).sum() / s) / n_px, "r": float(np.sqrt(s / np.pi)) / n_px}   # fractions of the field


class _Rig:
    def __init__(self, m):
        self.m = m
        self.n = 0
        self.opt = m.optics
        self.c2 = m.optics.aperture_mechanisms.C2

    def beam(self, intensity, size=SIZE, expo=EXPO):
        self.opt.intensity = float(intensity)
        d = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, expo).data.astype(float)
        self.n += 1
        return _beam(d)

    def pos_um(self):
        p = self.c2.position
        return np.array([p.x, p.y]) * 1e6

    def set_pos_um(self, a):
        self.c2.position = Point(float(a[0]) * 1e-6, float(a[1]) * 1e-6)


def _choose_intensities(rig, i0):
    """Intensities with a fully visible disc (radius 10..33 % of the field); lowest and highest -> (I_lo, I_hi)."""
    for half_range, step in ((0.10, 0.02), (0.24, 0.03)):
        good = []
        for j in range(-int(round(half_range / step)), int(round(half_range / step)) + 1):
            iv = i0 + j * step
            if not 0.02 < iv < 0.98:
                continue
            b = rig.beam(iv, SCAN_SIZE, SCAN_EXPO)
            if b["state"] == "ok" and 0.10 <= b["r"] <= 0.33:
                good.append(iv)
        if len(good) >= 2 and good[-1] - good[0] >= 0.03:
            return good[0], good[-1]
    return None


def _delta(rig, a, i_lo, i_hi):
    """Beam-centre displacement (px of the SIZE frame) between I_hi and I_lo at aperture position a (um)."""
    rig.set_pos_um(a)
    # Lens hysteresis: the disc centre depends on the direction of the last intensity move (found in the twin: a
    # constant ~1.6 px jump).  Approach BOTH measurement intensities from below (I_lo - run_in -> I_lo -> I_hi, both
    # upward moves), so the hysteresis shift is the same in both frames and cancels in D.
    rig.opt.intensity = float(i_lo - RUN_IN)
    b_lo = rig.beam(i_lo)
    b_hi = rig.beam(i_hi)
    if b_lo["state"] != "ok" or b_hi["state"] != "ok":
        return None
    return np.array([b_hi["cx"] - b_lo["cx"], b_hi["cy"] - b_lo["cy"]]) * SIZE


def run(microscope, probe_um=3.0, tol_um=0.08, max_corrections=3, **_):
    m = microscope
    out = {"ok": False}
    rig = None
    i_start = None
    try:
        rig = _Rig(m)
        i_start = float(m.optics.intensity)
        a0 = rig.pos_um()
        out["aperture_start_um"] = [float(a0[0]), float(a0[1])]
        iv = _choose_intensities(rig, i_start)
        if iv is None:
            out["reason"] = "no intensity range with a fully visible beam disc"
            return out
        i_lo, i_hi = iv
        out.update(intensity_lo=i_lo, intensity_hi=i_hi)

        d0 = _delta(rig, a0, i_lo, i_hi)
        if d0 is None:
            out["reason"] = "beam disc not measurable at the start position"
            return out

        # --- Jacobian J[:, k] = d D / d a_k (px per um), by test moves of the aperture
        J = np.zeros((2, 2))
        for k in range(2):
            step = probe_um
            col = None
            for _ in range(4):
                ek = np.zeros(2)
                ek[k] = step
                dk = _delta(rig, a0 + ek, i_lo, i_hi)
                if dk is None:                      # disc left the field: try a smaller / the opposite move
                    step = -0.5 * step
                    continue
                resp = np.linalg.norm(dk - d0)
                if resp < 4.0 and abs(step) < 30.0:   # response too weak (< 4 px): move further
                    step = float(np.sign(step)) * min(abs(step) * 6.0 / max(resp, 0.3), 30.0)
                    col = (dk - d0) / ek[k]
                    continue
                col = (dk - d0) / ek[k] if ek[k] != 0 else None
                break
            if col is None:
                rig.set_pos_um(a0)
                out["reason"] = "aperture test move gave no measurable beam response"
                return out
            J[:, k] = col
        out["jacobian_px_per_um"] = J.tolist()
        if abs(np.linalg.det(J)) < 1e-6 or np.linalg.cond(J) > 1e3:
            rig.set_pos_um(a0)
            out["reason"] = "singular response matrix"
            return out

        # --- correction loop: D(a) = 0
        Jinv = np.linalg.inv(J)
        a = a0.copy()
        d = d0
        e = Jinv @ d
        out["offset_est_start_um"] = [float(e[0]), float(e[1])]      # aperture offset estimated from the walk
        for it in range(max_corrections + 1):
            if np.linalg.norm(e) < tol_um:
                break
            step = -e
            nrm = np.linalg.norm(step)
            if nrm > 40.0:
                step *= 40.0 / nrm
            a = a + step
            if it == max_corrections:               # last correction: applied, not re-measured
                rig.set_pos_um(a)
                break
            d = _delta(rig, a, i_lo, i_hi)
            if d is None:
                out["reason"] = "beam disc lost after a correction"
                return out
            e = Jinv @ d
        rig.set_pos_um(a)
        out.update(ok=bool(np.linalg.norm(e) < 3 * tol_um), aperture_end_um=[float(a[0]), float(a[1])],
                   residual_est_um=float(np.linalg.norm(e)), residual_delta_px=[float(d[0]), float(d[1])])
        return out
    except Exception as ex:                            # never raise: report what happened
        out["reason"] = "exception: %r" % (ex,)
        return out
    finally:
        try:
            if i_start is not None:
                m.optics.intensity = i_start
        except Exception:
            pass
        out["n_frames"] = rig.n if rig is not None else 0
