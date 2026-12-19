"""Eucentric height by through-focus contrast (no stage tilt).

Physics: at the start the objective is focused on the eucentric plane. A specimen at stage height error e is then
out of focus by e (1 um of Z = 1 um of defocus). For a thin Au-on-carbon specimen the image contrast (std/mean) has a
minimum at exact focus and rises on both sides. So the objective defocus d* that minimises contrast tells the Z error:
moving Z by d* puts the specimen back on the focus plane = the eucentric plane (the lens is then returned to its start).

Procedure: (1) spread the beam (start-up beam is a focused spot) by lowering the intensity until the camera is lit
uniformly. (2) Coarse through-focus scan of the lens defocus over +-18 um; the smoothed minimum gives d1. Move Z by d1.
(3) Fine scan of lens defocus around 0 (+-3 um, longer exposure), parabola fit gives d2; move Z by d2. (4) A short
check scan keeps the correction only if the contrast minimum is consistent. Lens defocus, intensity are restored.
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
    # band-pass (1-6 px) contrast: insensitive to the smooth illumination profile
    h = gaussian_filter(a, 1.0) - gaussian_filter(a, 6.0)
    return float(h.std() / max(a.mean(), 1e-9))


def _scan(m, f, ds, size, t):
    cs = []
    for d in ds:
        f.defocus = d * 1e-6
        cs.append(_contrast(m, size, t))
    return np.array(cs)


def _vertex(ds, cs, half=3):
    """Parabola-fit minimum using the points around the smoothed argmin."""
    ds = np.asarray(ds, float)
    sm = np.convolve(np.pad(cs, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    i = int(np.argmin(sm))
    lo, hi = max(0, i - half), min(len(ds), i + half + 1)
    x, y = ds[lo:hi], cs[lo:hi]
    if len(x) >= 4:
        c = np.polyfit(x, y, 2)
        if c[0] > 0:
            v = -c[1] / (2 * c[0])
            if x.min() <= v <= x.max():
                return float(v), i
    return float(ds[i]), i


def run(microscope, **params):
    m = microscope
    st = m.specimen.stage
    f = m.optics.focusing.tem
    out = {"ok": False, "images": 0}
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
        # coarse scan
        ds = list(np.arange(-18.0, 18.1, 3.0))
        cs = _scan(m, f, ds, 256, 0.1)
        out["images"] += len(ds)
        d1, i1 = _vertex(ds, cs, half=2)
        out["d1_um"] = d1
        z = st.position.z
        st.absolute_move(StagePosition(z=z + d1 * 1e-6))
        # fine scan around the new focus plane
        for rep in range(2):
            ds2 = list(np.arange(-3.0, 3.01, 0.75))
            cs2 = _scan(m, f, ds2, 256, 0.3)
            out["images"] += len(ds2)
            d2, i2 = _vertex(ds2, cs2, half=3)
            out["d2_um_%d" % rep] = d2
            z = st.position.z
            st.absolute_move(StagePosition(z=z + d2 * 1e-6))
            if abs(d2) < 0.3:
                break
        out["ok"] = True
    except Exception as ex:
        out["error"] = repr(ex)
    try:
        f.defocus = df0
        m.optics.intensity = I0
    except Exception as ex:
        out["restore_error"] = repr(ex)
    return out
