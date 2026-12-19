"""Shared pieces for the C2 work (dev): small-beam walk slope across the crossover."""
import math, numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

def frame(m, exp, n=512):
    scr = m.detectors.screen
    if str(scr.position) != "Inserted": scr.insert()
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, exp).data.astype(float)

def beam(m, exp=0.005):
    """centroid (half-widths, x right, y up) and radius of the lit disc; exposure raised until it is seen"""
    for g in (1, 4, 16):
        a = frame(m, exp * g); peak = np.percentile(a, 99.9)
        if peak > max(5 * np.median(a), 20): break
    else:
        return None
    w = np.clip(a - 0.5 * peak, 0, None); s = w.sum()
    n = a.shape[0]; ys, xs = np.mgrid[0:n, 0:n]
    u = (xs + 0.5) / (n / 2) - 1; v = 1 - (ys + 0.5) / (n / 2)
    cu, cv = (w * u).sum() / s, (w * v).sum() / s
    lit = a > 0.5 * peak
    r = math.sqrt(lit.sum() / math.pi) / (n / 2)
    edge = lit[:2].any() or lit[-2:].any() or lit[:, :2].any() or lit[:, -2:].any()
    return {"c": np.array([cu, cv]), "r": r, "edge": bool(edge)}

def crossover(m, lo=0.30, hi=0.75):
    """intensity of the smallest beam (coarse 0.01 steps over visible settings, then 0.002)"""
    best = None
    for grid in (np.arange(lo, hi, 0.01), None):
        if grid is None: grid = best[1] + np.arange(-0.012, 0.0121, 0.002)
        for i in grid:
            m.optics.intensity = float(i); b = beam(m)
            if b is not None and not b["edge"] and (best is None or b["r"] < best[0]):
                best = (b["r"], float(i))
    m.optics.intensity = best[1]
    return best[1]

def centre_beam(m, J=None, tries=4):
    """put the beam at the screen centre with beam shift (J: d centroid / d beam shift, measured if None)"""
    defl = m.optics.deflectors
    if J is None:
        b0 = beam(m)["c"]; bs = defl.beam_shift; cols = []
        for d in ((0.2e-6, 0), (0, 0.2e-6)):
            defl.beam_shift = Point(bs.x + d[0], bs.y + d[1]); cols.append((beam(m)["c"] - b0) / 0.2e-6)
        defl.beam_shift = bs; J = np.column_stack(cols)
    for _ in range(tries):
        b = beam(m)
        if b is None or np.hypot(*b["c"]) < 0.02: break
        d = np.linalg.solve(J, b["c"]); bs = defl.beam_shift
        defl.beam_shift = Point(bs.x - d[0], bs.y - d[1])
    return J

def slope(m, I0, D=0.02, reps=1):
    """walk of the beam centre per intensity unit, from I0 +- D (half-widths per unit)"""
    out = []
    for _ in range(reps):
        m.optics.intensity = I0 + D; a = beam(m)
        m.optics.intensity = I0 - D; b = beam(m)
        out.append((a["c"] - b["c"]) / (2 * D))
    m.optics.intensity = I0
    return np.mean(out, axis=0), a["r"], b["r"]
