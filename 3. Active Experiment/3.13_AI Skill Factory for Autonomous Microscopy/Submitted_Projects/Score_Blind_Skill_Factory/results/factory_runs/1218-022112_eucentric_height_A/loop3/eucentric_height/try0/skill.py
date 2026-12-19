"""Eucentric height by through-focus contrast (no stage tilt).

Physics: at the start the objective is focused on the eucentric plane. A specimen at stage height error e is then
out of focus by e (1 um of Z = 1 um of defocus). For a thin Au-on-carbon specimen the band-passed image contrast
(std/mean) has a minimum at exact focus and rises on both sides. The objective defocus d* that minimises contrast gives
the Z error; moving Z by d* puts the specimen on the focus plane. The sign of the Z move is not assumed: after each move
the next fine scan must show a smaller |d|; if it grows, the move is undone and the sign flipped.
Ignored effects: Cs and the contrast-transfer offset shift the minimum by roughly Cs*theta^2 ~ tens of nm at low
magnification (negligible versus the 0.3 um tolerance); drift (~nm/s) and lens hysteresis are small compared with
1 um steps; the lens defocus is restored at the end, intensity too.

Procedure: (1) spread the beam by lowering intensity until the camera is lit uniformly. (2) coarse defocus scan
(+-18 um, 3 um step), smoothed parabola minimum d1, move Z. (3) fine scans (+-2.25 um) repeated until |d| < 0.15 um.
ok is True only if the last fine scan had its minimum inside the scan range with |d| < 0.3 um (measured convergence).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "eucentric_height", "task": "eucentric_height", "instrument": "TEM",
         "description": "Set stage Z to the eucentric height from the through-focus contrast minimum.",
         "parameters": {}}


def _contrast(m, size, t):
    a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t).data.astype(float)
    h = gaussian_filter(a, 1.0) - gaussian_filter(a, 6.0)
    return float(h.std() / max(a.mean(), 1e-9))


def _scan(m, f, ds, size, t):
    cs = []
    for d in ds:
        f.defocus = d * 1e-6
        cs.append(_contrast(m, size, t))
    return np.array(cs)


def _vertex(ds, cs, half=3):
    """Parabola-fit minimum around the smoothed argmin. Returns (d, index, at_edge)."""
    ds = np.asarray(ds, float)
    sm = np.convolve(np.pad(cs, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    i = int(np.argmin(sm))
    edge = i <= 0 or i >= len(ds) - 1
    lo, hi = max(0, i - half), min(len(ds), i + half + 1)
    x, y = ds[lo:hi], cs[lo:hi]
    if len(x) >= 4:
        c = np.polyfit(x, y, 2)
        if c[0] > 0:
            v = -c[1] / (2 * c[0])
            if x.min() <= v <= x.max():
                return float(v), i, edge
    return float(ds[i]), i, edge


def run(microscope, **params):
    m = microscope
    st = m.specimen.stage
    f = m.optics.focusing.tem
    out = {"ok": False, "images": 0, "z_moved_um": 0.0}
    I0 = m.optics.intensity
    df0 = f.defocus
    try:
        for k in range(12):
            a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.1).data.astype(float)
            out["images"] += 1
            g = gaussian_filter(a, 3)
            med = np.median(g)
            if np.percentile(g, 2) > 0.8 * med and np.percentile(g, 98) < 1.25 * med:
                break
            m.optics.intensity = max(0.0, m.optics.intensity - 0.04)

        def move(d):
            z = st.position.z
            st.absolute_move(StagePosition(z=z + d * 1e-6))
            out["z_moved_um"] += d

        ds = list(np.arange(-18.0, 18.1, 3.0))
        cs = _scan(m, f, ds, 256, 0.1)
        out["images"] += len(ds)
        d1, i1, e1 = _vertex(ds, cs, half=2)
        out["d1_um"] = d1
        out["coarse_edge"] = bool(e1)
        move(d1)
        prev = None
        sign = 1.0
        conv = False
        for rep in range(4):
            ds2 = list(np.arange(-2.25, 2.26, 0.75))
            cs2 = _scan(m, f, ds2, 256, 0.3)
            out["images"] += len(ds2)
            d2, i2, e2 = _vertex(ds2, cs2, half=3)
            out["d2_um_%d" % rep] = d2
            if prev is not None and abs(d2) > abs(prev) + 0.3 and rep > 0:
                # the last move made things worse: undo it and flip the sign convention
                move(-sign * prev)
                sign = -sign
                prev = None
                continue
            if abs(d2) < 0.15 and not e2:
                if abs(d2) > 0.05:
                    move(sign * d2)
                conv = True
                break
            move(sign * d2)
            prev = d2
            conv = (abs(d2) < 0.3) and not e2
        out["ok"] = bool(conv)
        out["sign"] = sign
    except Exception as ex:
        out["error"] = repr(ex)
    try:
        f.defocus = df0
        m.optics.intensity = I0
    except Exception as ex:
        out["restore_error"] = repr(ex)
    return out
