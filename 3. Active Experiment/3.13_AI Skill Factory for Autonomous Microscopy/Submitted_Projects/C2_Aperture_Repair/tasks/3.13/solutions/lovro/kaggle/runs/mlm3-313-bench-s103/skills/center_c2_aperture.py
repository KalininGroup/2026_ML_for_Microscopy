"""Centre the C2 condenser aperture (TEM), the textbook way, with vendor AutoScript calls only.

A focused spot (C2 crossover) does not move with the C2 aperture; it is put on the screen centre with beam shift.
A spread beam is displaced by an off-centre aperture: it is put on the centre by moving the aperture. Both responses
are measured (2x2 Jacobians) on the FluCam and the two corrections alternate until the spread beam stays centred.
The spot/spread intensities come from a crossover scan done at run time, so nothing is tied to a calibration."""
import math
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: focused spot centred with beam shift, spread beam centred with the "
                        "C2 aperture position, iterated with measured Jacobians (FluCam).",
         "parameters": {"mag": 20000, "tol": 0.003}}


def _frame(m, exp, n=512):
    scr = m.detectors.screen
    if str(scr.position) != "Inserted":
        scr.insert()
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, exp).data.astype(float)


def _beam(m, exp):
    """Lit-area centroid (field half-widths, x right, y up), radius, peak; None if no beam in view."""
    for g in (1, 10):
        a = _frame(m, exp * g)
        peak = np.percentile(a, 99.95)
        if peak > max(5 * np.median(a), 20):
            break
    else:
        return None
    w = np.clip(a - 0.25 * peak, 0, None)             # weighted centroid above a quarter of the peak
    s = w.sum()
    if s <= 0:
        return None
    n = a.shape[0]
    ys, xs = np.mgrid[0:n, 0:n]
    u = (xs + 0.5) / (n / 2) - 1
    v = 1 - (ys + 0.5) / (n / 2)
    cu, cv = float((w * u).sum() / s), float((w * v).sum() / s)
    r = 2 * math.sqrt(float((w * ((u - cu) ** 2 + (v - cv) ** 2)).sum() / s) / 2)
    edge = (w[:3].sum() + w[-3:].sum() + w[:, :3].sum() + w[:, -3:].sum()) / s
    return {"c": np.array([cu, cv]), "r": r, "peak": float(peak), "edge": float(edge)}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


def _crossover(m, exp):
    """Intensity of the C2 crossover: the setting with the highest peak on the FluCam (coarse, then fine)."""
    best = None
    for grid in (np.linspace(0.2, 0.8, 13), None):
        if grid is None:
            grid = best[1] + np.linspace(-0.04, 0.04, 9)
        for i in grid:
            m.optics.intensity = float(i)
            b = _beam(m, exp)
            if b is not None and (best is None or b["peak"] > best[0]):
                best = (b["peak"], float(i))
    return best[1] if best else None


def run(m, mag=20000, tol=0.003, spot_exp=0.005, spread_exp=0.02, max_iter=12):
    defl = m.optics.deflectors
    c2 = m.optics.aperture_mechanisms.C2
    if str(c2.insertion_state) != "Inserted":
        c2.insert()
    _set_mag(m, mag)
    i_start = m.optics.intensity
    i0 = _crossover(m, spot_exp)
    if i0 is None:
        m.optics.intensity = i_start
        return {"ok": False, "why": "no beam on the FluCam"}

    def spot():
        m.optics.intensity = i0
        return _beam(m, spot_exp)

    # a spread beam of about half the field: find the intensity offset on the far side of the crossover
    i_spread = None
    for di in (0.04, 0.06, 0.08, 0.10, 0.13, -0.04, -0.06, -0.08, -0.10, -0.13):
        m.optics.intensity = i0 + di
        b = _beam(m, spread_exp)
        if b is not None and 0.3 < b["r"] < 0.6:
            i_spread = i0 + di
            break
    if i_spread is None:
        i_spread = i0 + 0.06

    def spread():
        m.optics.intensity = i_spread
        return _beam(m, spread_exp)

    def jac(measure, get, set_, probe):
        base = get(); c0 = measure()["c"]; cols = []
        for d in ((probe, 0.0), (0.0, probe)):
            set_(Point(base.x + d[0], base.y + d[1]))
            cols.append((measure()["c"] - c0) / probe)
        set_(base)
        return np.column_stack(cols)

    def centre_spot(J):
        for _ in range(4):
            b = spot()
            if b is None or np.hypot(*b["c"]) < tol:
                return b
            d = np.linalg.solve(J, b["c"])
            bs = defl.beam_shift
            defl.beam_shift = Point(bs.x - d[0], bs.y - d[1])
        return spot()

    fov = 3e-6                                          # rough FluCam field at 20 kx, only sets the probe step
    Jb = jac(spot, lambda: defl.beam_shift, lambda p: setattr(defl, "beam_shift", p), 0.1 * fov / 2)
    centre_spot(Jb)
    Ja = jac(spread, lambda: c2.position, lambda p: setattr(c2, "position", p), 2e-6)
    hist = []
    for it in range(max_iter):
        b = spread()
        e = float(np.hypot(*b["c"]))
        hist.append(round(e, 4))
        if e < tol:
            break
        d = np.linalg.solve(Ja, b["c"])
        n = float(np.hypot(*d))
        if n > 8e-6:
            d *= 8e-6 / n
        p = c2.position
        c2.position = Point(p.x - d[0], p.y - d[1])
        centre_spot(Jb)
    centre_spot(Jb)
    m.optics.intensity = i_spread
    return {"ok": hist[-1] < 3 * tol if hist else False, "spread_error": hist, "crossover": i0, "spread_intensity": i_spread}
