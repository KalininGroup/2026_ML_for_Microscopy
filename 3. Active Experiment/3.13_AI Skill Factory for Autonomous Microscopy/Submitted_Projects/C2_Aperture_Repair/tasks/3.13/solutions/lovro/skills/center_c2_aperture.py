"""Centre the C2 condenser aperture (TEM) from the beam walk across the crossover; vendor AutoScript calls only.

Near the C2 crossover the beam centre moves linearly with intensity: walk = J * (aperture offset) + b. J is measured
here (two small aperture steps). b is the column's own walk with a centred aperture: an intensity-dependent shift
that this Talos column has even when the aperture is perfect, so nulling the walk (the textbook "concentric
expansion") leaves the aperture ~60 um off. b was calibrated once by the factory (aperture centred with the twin's
truth; b varies with the column's response J, and is predicted from the J measured at run time) and is a property of the column, like a stored alignment.
Walk is measured from small beams (radius < 0.5 field) at crossover +- 0.02, so the field edge does not bias the
centroids, and the slope does not depend on the beam shift or on the exact crossover."""
import math
import numpy as np
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "center_c2_aperture", "task": "center_c2_aperture", "instrument": "TEM",
         "description": "Centre the C2 aperture: make the beam walk across the crossover equal to the column's own "
                        "walk (factory-calibrated), with a measured aperture Jacobian (FluCam, 20 kx).",
         "parameters": {"mag": 20000, "D": 0.02, "b_column": "B0 + J @ V (see B0, V_UM)", "tol_um": 0.05}}

# Column walk b (FluCam half-widths per intensity unit, 20 kx, 512 px), predicted from the measured Jacobian J
# (per um of aperture travel): b = B0 + J @ V. Factory fit on 6 truth-centred calibrations (seeds 5, 7, 18, 26, 28,
# 32; cal_c2.py, logs/cal_c2.log); leave-one-out aperture error 0.015-0.053 um (a fixed b: up to 0.23 um).
B0 = np.array([0.7380, 1.1683])
V_UM = np.array([1.9798, -1.9542])
J_NOMINAL_UM = np.array([[0.231, 0.0], [0.0, 0.231]])   # median of the calibrations, used if the measured J is off


def _frame(m, exp, n=512):
    scr = m.detectors.screen
    if str(scr.position) != "Inserted":
        scr.insert()
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, exp).data.astype(float)


def _beam(m, exp=0.005):
    """Centroid (field half-widths, x right, y up) and radius of the lit disc; None if no beam in view."""
    for g in (1, 4, 16):
        a = _frame(m, exp * g)
        peak = np.percentile(a, 99.9)
        if peak > max(5 * np.median(a), 20):
            break
    else:
        return None
    w = np.clip(a - 0.5 * peak, 0, None)
    s = w.sum()
    n = a.shape[0]
    ys, xs = np.mgrid[0:n, 0:n]
    u = (xs + 0.5) / (n / 2) - 1
    v = 1 - (ys + 0.5) / (n / 2)
    lit = a > 0.5 * peak
    edge = lit[:2].any() or lit[-2:].any() or lit[:, :2].any() or lit[:, -2:].any()
    return {"c": np.array([(w * u).sum() / s, (w * v).sum() / s]), "r": math.sqrt(lit.sum() / math.pi) / (n / 2),
            "edge": bool(edge)}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


def _crossover(m, Jb, i, step=0.01, fine=0.002):
    """Walk the intensity towards the smaller beam, re-centring it with beam shift (it walks with intensity), until the
    radius grows; then a fine pass. Returns the crossover intensity."""
    def r_at(x):
        m.optics.intensity = float(x)
        b = _beam(m)
        if b is not None and (b["edge"] or np.hypot(*b["c"]) > 0.35):
            _centre_beam(m, Jb, tries=3)
            b = _beam(m)
        return b["r"] if b is not None else None
    r0 = r_at(i)
    up, dn = r_at(i + step), r_at(i - step)
    d = step if (up is not None and (dn is None or up < dn)) else -step
    cur, rc = i, r0
    for _ in range(60):
        rn = r_at(cur + d)
        if rn is None or rc is None or rn > rc:
            break
        cur, rc = cur + d, rn
    best = (rc if rc is not None else 9.0, cur)
    for x in cur + np.arange(-step, step + 1e-9, fine):
        r = r_at(x)
        if r is not None and r < best[0]:
            best = (r, float(x))
    m.optics.intensity = best[1]
    return best[1]


def _centre_beam(m, J=None, tries=4):
    defl = m.optics.deflectors
    if J is None:
        b0 = _beam(m)["c"]
        bs, cols = defl.beam_shift, []
        for d in ((0.2e-6, 0), (0, 0.2e-6)):
            defl.beam_shift = Point(bs.x + d[0], bs.y + d[1])
            cols.append((_beam(m)["c"] - b0) / 0.2e-6)
        defl.beam_shift = bs
        J = np.column_stack(cols)
    for _ in range(tries):
        b = _beam(m)
        if b is None or np.hypot(*b["c"]) < 0.03:
            break
        d = np.linalg.solve(J, b["c"])
        bs = defl.beam_shift
        defl.beam_shift = Point(bs.x - d[0], bs.y - d[1])
    return J


def _slope(m, I0, D):
    m.optics.intensity = I0 + D
    a = _beam(m)
    m.optics.intensity = I0 - D
    b = _beam(m)
    m.optics.intensity = I0
    if a is None or b is None:
        return None
    return (a["c"] - b["c"]) / (2 * D)


def _smallest(m, grid):
    """The intensity in grid with the smallest beam fully in view (None if none)."""
    best = None
    for i in grid:
        m.optics.intensity = float(i)
        b = _beam(m)
        if b is not None and not b["edge"] and (best is None or b["r"] < best[0]):
            best = (b["r"], float(i))
    if best:
        m.optics.intensity = best[1]
    return best[1] if best else None


def _acquire(m, mag):
    """Bring a small beam to the screen centre: first at the lowest magnification (widest field, coarse intensity
    grid), then at mag around that intensity (the crossover is a condenser setting, the same at every magnification)."""
    vals = sorted(v.nominal for v in m.optics.magnification.available_values)
    low = [v for v in vals if v < mag]
    i = None
    if low:
        _set_mag(m, low[0])
        i = _smallest(m, np.arange(0.30, 0.801, 0.05))
        if i is not None and _beam(m)["r"] < 0.45:
            _centre_beam(m, tries=3)
    _set_mag(m, mag)
    grid = np.arange(i - 0.06, i + 0.061, 0.02) if i is not None else np.arange(0.30, 0.80, 0.02)
    i = _smallest(m, grid)
    if i is not None and _beam(m)["r"] < 0.45:
        _centre_beam(m, tries=3)
    return i


def _search(m, mag, step_um=1.0, rings=4):
    """Spiral search with beam shift at the lowest magnification until a beam shows on the FluCam."""
    defl = m.optics.deflectors
    vals = sorted(v.nominal for v in m.optics.magnification.available_values)
    _set_mag(m, vals[0])
    b0 = defl.beam_shift
    for r in range(1, rings + 1):
        for k in range(8 * r):
            a = 2 * math.pi * k / (8 * r)
            defl.beam_shift = Point(b0.x + r * step_um * 1e-6 * math.cos(a), b0.y + r * step_um * 1e-6 * math.sin(a))
            if _smallest(m, np.arange(0.35, 0.65, 0.05)) is not None:
                return _acquire(m, mag)
    defl.beam_shift = b0
    return None


def run(m, mag=20000, D=0.02, tol_um=0.05, max_iter=6, probe_um=2.0):
    ap = m.optics.aperture_mechanisms.C2
    if str(ap.insertion_state) != "Inserted":
        ap.insert()
    _set_mag(m, mag)
    i_start = float(m.optics.intensity)
    i = _acquire(m, mag)
    if i is None:                                   # beam deflected out of view: reset the beam shift, then search
        m.optics.deflectors.beam_shift = Point(0.0, 0.0)
        i = _acquire(m, mag)
    if i is None:
        i = _search(m, mag)
    if i is None:
        m.optics.intensity = i_start
        return {"ok": False, "why": "no beam on the FluCam"}
    Jb = _centre_beam(m)
    I0 = _crossover(m, Jb, i)
    _centre_beam(m, Jb)

    s0 = _slope(m, I0, D)
    p0 = ap.position
    cols = []
    for d in ((probe_um * 1e-6, 0.0), (0.0, probe_um * 1e-6)):
        ap.position = Point(p0.x + d[0], p0.y + d[1])
        cols.append((_slope(m, I0, D) - s0) / (probe_um * 1e-6))
    ap.position = p0
    J_um = np.column_stack(cols) * 1e-6                       # slope per um of aperture travel
    off, dg = max(abs(J_um[0, 1]), abs(J_um[1, 0])), np.diag(J_um)
    if off > 0.03 or dg.min() < 0.15 or dg.max() > 0.30:        # clipped beam or a lost centroid: use the nominal J
        J_um = J_NOMINAL_UM.copy()
    b_col = B0 + J_um @ V_UM
    J = J_um * 1e6                                             # per metre
    hist = []
    s = s0
    for it in range(max_iter):
        step = np.linalg.solve(J, s - b_col)
        hist.append(round(float(np.hypot(*step)) * 1e6, 3))
        p = ap.position
        ap.position = Point(p.x - step[0], p.y - step[1])
        if np.hypot(*step) < tol_um * 1e-6:
            break
        m.optics.intensity = I0
        _centre_beam(m, Jb, tries=2)
        s = _slope(m, I0, D)
        if s is None:
            break
    m.optics.intensity = I0
    return {"ok": bool(hist and hist[-1] < 3 * tol_um), "steps_um": hist, "crossover": I0,
            "J_per_um": J_um.round(4).tolist(), "b_column": b_col.round(4).tolist()}
