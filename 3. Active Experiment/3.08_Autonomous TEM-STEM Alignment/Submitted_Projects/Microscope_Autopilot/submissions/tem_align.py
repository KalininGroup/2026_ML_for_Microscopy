"""Vectorial joint-fit alignment for TEM focus and two-fold astigmatism."""

import math
import numpy as np

GOOD_FIT = 0.4
DF_STEP = 80.0     # nm perturbation for Jacobian
A_STEP = 20.0      # nm astigmatism-vector perturbation


def _state_vec(tem):
    st = tem.state()
    ab = st["aberrations"]
    a = float(ab["A1"])
    ang = float(ab["A1a"])
    th = math.radians(2.0 * ang)
    return np.array(
        [float(st["defocus_nm"]),
         a * math.cos(th),
         a * math.sin(th)],
        dtype=float,
    )


def _set_vec(tem, v):
    df = float(v[0])
    ax = float(v[1])
    ay = float(v[2])
    a = math.hypot(ax, ay)
    if a < 1e-9:
        ang = 0.0
    else:
        ang = (math.degrees(math.atan2(ay, ax)) / 2.0) % 180.0
    tem.set(defocus_nm=df)
    tem.aberrations(A1=(a, ang))


def _measure(tem):
    try:
        r = tem.analyze("fit_ctf")["result"]
        df = float(r["defocus_nm"])
        a = float(r["astigmatism_nm"])
        ang = float(r["astigmatism_deg"])
        score = float(r["score"])
    except Exception:
        return None, -1.0
    th = math.radians(2.0 * ang)
    m = np.array(
        [df, a * math.cos(th), a * math.sin(th)],
        dtype=float,
    )
    return m, score


def _good(m, score):
    if m is None:
        return False
    return score >= GOOD_FIT and abs(m[0]) > 25.0


def _find_good(tem):
    v0 = _state_vec(tem)
    m, sc = _measure(tem)
    if _good(m, sc):
        return v0, m

    base_df = v0[0]
    offsets = (-80.0, 80.0, -160.0, 160.0, -240.0, 240.0,
               -400.0, 400.0, -600.0, 600.0)
    for off in offsets:
        v = v0.copy()
        v[0] = base_df + off
        _set_vec(tem, v)
        v = _state_vec(tem)          # the knob as it really is (it clips at its limits)
        m, sc = _measure(tem)
        if _good(m, sc):
            return v, m

    _set_vec(tem, v0)
    return None, None


def _col(tem, v0, m0, idx, step):
    # The knobs clip at their limits (the defocus knob stops at +-150 nm), so each
    # column is divided by the change that actually happened, read back from the
    # microscope, not by the change that was asked for.
    for s in (step, -step, step / 3.0, -step / 3.0):
        vp = v0.copy()
        vp[idx] += s
        _set_vec(tem, vp)
        actual = _state_vec(tem)[idx] - v0[idx]
        if abs(actual) < 0.25 * abs(s):
            continue
        mp, sp = _measure(tem)
        if _good(mp, sp):
            return (mp - m0) / actual
    return None


# Fallback for the rare start where the joint fit cannot get three clean Jacobian
# columns (large astigmatism on top of a large focus offset): the kit's public example
# algorithm, baseline_submission.py (TEM-view, (c) Roberto dos Reis, used and adapted
# under the TEM-view hackathon license). It is slower but did not fail on any seed tried.
def _b_measure(tem):
    r = tem.analyze("fit_ctf")["result"]
    ok = r["score"] >= GOOD_FIT and abs(r["defocus_nm"]) > 25
    return r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"], ok


def _b_signed(tem, step=20):
    df1, a, ang, ok = _b_measure(tem)
    knob = tem.state()["defocus_nm"]
    tem.set(defocus_nm=knob + step)
    df2, _, _, ok2 = _b_measure(tem)
    tem.set(defocus_nm=knob)
    if ok2 and abs((df2 - df1) + step) < abs((df2 - df1) - step):
        df1 = -df1
    return df1, a, ang, ok


def _b_stig(tem, a_nm, a_deg, cap=60):
    a_nm = min(a_nm, cap)
    k = tem.state()["aberrations"]
    kx, ky = k["A1"] * math.cos(math.radians(2 * k["A1a"])), k["A1"] * math.sin(math.radians(2 * k["A1a"]))
    mx, my = a_nm * math.cos(math.radians(2 * a_deg)), a_nm * math.sin(math.radians(2 * a_deg))
    nx, ny = kx - mx, ky - my
    tem.aberrations(A1=(math.hypot(nx, ny), math.degrees(math.atan2(ny, nx)) / 2 % 180))


def _b_move(tem, target, measured):
    tem.set(defocus_nm=tem.state()["defocus_nm"] + (target - measured))


def _baseline_focus(tem, target):
    start = tem.state()["defocus_nm"]
    for off in (0, -60, 60, -120, 120):
        tem.set(defocus_nm=start + off)
        df, a, ang, ok = _b_signed(tem)
        if ok:
            break
    else:
        return
    _b_move(tem, -80, df)
    last = None
    for _ in range(4):
        df, a, ang, ok = _b_measure(tem)
        if ok:
            last = df
            if a > 0.3:
                _b_stig(tem, a, ang)
    if last is not None:
        _b_move(tem, target, last)
    df, a, ang, ok = _b_signed(tem)
    if ok:
        _b_move(tem, target, df)


# ---------------------------------------------------------------- CTF-fit calibration
# fit_ctf is repeatable but not exact: near Scherzer focus it reads the defocus 0.2 to 2.0 nm low,
# by an amount that depends on the defocus itself (1.3 nm low at the target), and it reads a small
# fixed astigmatism (0.17 nm) when there is none. Both were measured once on local training seeds
# 1001-1005 with tem.challenge + tem.reveal, as the challenge README allows (never on seeds 1-220),
# and were identical on every seed tried. _CAL_FIT[i] is what the fit reads when the true defocus is
# _CAL_TRUE[i]. Like the corrector calibration, this belongs to this fitter, specimen and optics: on a
# real microscope it would be re-measured against a focal series.
_CAL_TRUE = np.arange(-95.8, -35.75, 0.5)          # nm, true defocus (121 points)
_CAL_FIT = np.array([
    -97.8, -97.1, -96.3, -95.6, -94.9, -94.3, -93.7, -93.0, -92.5, -92.0, -91.5,
    -91.0, -90.5, -90.0, -89.5, -89.1, -88.7, -88.2, -87.7, -87.3, -86.7, -86.2,
    -85.7, -85.1, -84.6, -84.0, -83.5, -83.0, -82.5, -82.0, -81.4, -80.9, -80.4,
    -79.8, -79.3, -78.7, -78.2, -77.6, -77.1, -76.5, -76.0, -75.5, -75.1, -74.6,
    -74.2, -73.7, -73.3, -72.9, -72.5, -72.0, -71.6, -71.2, -70.7, -70.3, -69.8,
    -69.3, -68.9, -68.5, -68.0, -67.5, -67.1, -66.6, -66.1, -65.6, -65.1, -64.6,
    -64.1, -63.6, -63.2, -62.7, -62.2, -61.7, -61.2, -60.7, -60.2, -59.7, -59.2,
    -58.7, -58.2, -57.7, -57.2, -56.6, -56.0, -55.5, -55.0, -54.4, -53.9, -53.3,
    -52.8, -52.3, -51.7, -51.2, -50.7, -50.1, -49.6, -49.1, -48.5, -48.0, -47.5,
    -46.9, -46.4, -45.9, -45.4, -44.9, -44.4, -44.0, -43.5, -43.1, -42.6, -42.2,
    -41.7, -41.3, -40.8, -40.4, -39.9, -39.5, -39.0, -38.5, -38.0, -37.4, -36.9])
_CAL_AT = -65.8            # the target the astigmatism offset was measured at (Scherzer, 200 kV)
_A_OFF = (-0.166, 0.0)     # fit's astigmatism vector at zero true astigmatism, nm
_A_GAIN = 1.1              # fit astigmatism per nm of true astigmatism
_DF_DONE = 0.1             # nm, calibrated defocus error at which the polish stops
_A_DONE = 0.12             # nm, calibrated astigmatism at which the polish stops
_POLISH_MAX = 4


def _polish(tem, target, m=None, sc=1.0):
    """Final approach on the calibrated fit. The knobs add to the true optics one for one, so each
    step is simply the calibrated error. Does nothing outside the calibrated range, and undoes any
    step that fails to reduce the calibrated error (a reversed sign convention would do that)."""
    if not (_CAL_TRUE[0] <= target <= _CAL_TRUE[-1]):
        return
    off = _A_OFF if abs(target - _CAL_AT) < 1.0 else (0.0, 0.0)
    prev_v = prev_err = None
    for _ in range(_POLISH_MAX):
        if m is None:
            m, sc = _measure(tem)
        if not _good(m, sc) or not (_CAL_FIT[0] <= m[0] <= _CAL_FIT[-1]):
            if prev_v is not None:
                _set_vec(tem, prev_v)      # the last step left the trusted range: go back
            return
        e_df = target - float(np.interp(m[0], _CAL_FIT, _CAL_TRUE))
        ex, ey = (m[1] - off[0]) / _A_GAIN, (m[2] - off[1]) / _A_GAIN
        err = abs(e_df) + math.hypot(ex, ey)
        if prev_err is not None and err > prev_err:
            _set_vec(tem, prev_v)          # the last step made it worse: undo it and stop
            return
        if abs(e_df) <= _DF_DONE and math.hypot(ex, ey) <= _A_DONE:
            return
        v = _state_vec(tem)
        prev_v, prev_err = v.copy(), err
        v[0] += e_df
        v[1] -= ex
        v[2] -= ey
        _set_vec(tem, v)
        if float(np.max(np.abs(_state_vec(tem) - prev_v))) < 1e-6:
            return                          # a knob is pinned at its limit: nothing more to gain
        m = None


# ---------------------------------------------------------------- corrector-ronch
# Measure the Hessian H of the aberration function from the Ronchigram and cancel
# all six aberrations together, in a damped closed loop.
#
# Physics: the Ronchigram is a shadow image of the specimen; the local magnification
# at angle theta is H(theta) = d2 chi / d theta2 (geometric part, Angstrom). For an
# isotropic specimen the structure tensor G = <grad I grad I^T> = s H^2. A defocus
# probe +-d adds d*I to H, so G(+d) - G(-d) = 4 s d H exactly: linear in H, signs
# included. H is linear in the 10 aberration components, so one least-squares fit
# gives C1, A1, B2, A2, C3, A3 from two acquisitions.
# The raw fit is biased by the finite specimen (speckle statistics, flat-region
# blow-up); an affine map raw -> residual was fitted on 600 known states from
# training seeds 1001-1300 (tem.challenge + tem.reveal, local only); its offset was then
# refined twice from the loop's fixed point on training seeds 1351-1366. Weights embedded here;
# scripts/wp05_corrector.py reproduces them. Held-out check: seeds 1301-1350.

from scipy.ndimage import uniform_filter

_PROBE_NM = 20.0          # defocus probe +-d
_WIN = 21                 # structure-tensor window, px
_STEP, _RMIN, _RMAX = 3, 6, 90   # sample grid on the Ronchigram, px from centre
_S = 4.0e-8               # structure-tensor scale (absorbed by the calibration)
_GAIN = 0.6               # damped correction: robust when the first estimates are poor
_QUIET = 1.0              # stop when the summed correction is below this (pi/4 units at 30 mrad)
_UNIT = np.array([10, 10, 10, 10, 10, 10, 10, 1e4, 1e4, 1e4], float)   # knob unit -> Angstrom
# phase at 30 mrad per knob unit, in pi/4 (C1, A1 nm; B2, A2 nm; C3, A3 um)
_PHASE = np.array([1.43, 1.43, 1.43, 0.086, 0.086, 0.029, 0.029, 0.645, 0.645, 0.645])
_CAL_A = np.array([
    [0.60585, -0.022384, 0.0072756, -1.1984, -0.63535, 0.91315, 0.13934, 0.14704, 0.0019888, 0.030075],
    [-0.06794, 0.74885, 0.051016, -0.050451, 0.2203, -0.48207, -0.57897, 0.020186, -0.010008, 0.056303],
    [-0.030615, 0.038062, 0.79747, 0.22487, -0.10753, 0.52303, 0.70624, 0.00068182, 0.029057, 0.01581],
    [0.003604, 0.0027073, 0.00063176, 0.61389, -0.067783, -0.0080793, 0.043495, -0.0054655, 0.0013662, 0.002407],
    [0.0047514, 0.00068484, -0.00030627, 0.0091745, 0.68417, -0.01718, 0.021804, -0.0036561, -0.0011868, 0.0021476],
    [0.00090945, 0.00051399, 0.0012401, -0.027041, 0.036635, 0.91836, 0.037353, -0.00023346, 8.7844e-05, -5.5798e-05],
    [0.0010515, -0.00022981, 0.00035054, -0.002415, 0.0050213, 0.041081, 0.9182, 0.00091131, -0.00013466, 0.00017614],
    [-0.017677, -0.02466, -0.0080355, 0.015806, 0.057131, 0.70962, 0.7323, 0.82263, -0.041958, 0.018942],
    [-0.14008, -0.0041794, 0.031595, 0.63735, -0.31867, 0.17067, -0.53612, 0.013176, 0.95024, 0.035155],
    [-0.015672, 0.037053, -0.013298, 0.22919, 0.42701, -0.099984, 0.30888, 0.057535, -0.025476, 0.98649],
])
_CAL_B = np.array([0.4263, -0.6492, 0.3141, -6.162, -26.66, 19.13, -2.646, 0.05992, 0.03718, -0.0655])


def _hess_basis(x, y):
    o, z = np.ones_like(x), np.zeros_like(x)
    cols = [
        (o, z, o),                                  # C1
        (o, z, -o), (z, o, z),                      # A1x, A1y
        (6 * x, 2 * y, 2 * x), (2 * y, 2 * x, 6 * y),   # B2x, B2y
        (2 * x, -2 * y, -2 * x), (2 * y, 2 * x, -2 * y),  # A2x, A2y
        (3 * x * x + y * y, 2 * x * y, x * x + 3 * y * y),  # C3
        (3 * x * x - 3 * y * y, -6 * x * y, -3 * x * x + 3 * y * y),  # A3x
        (6 * x * y, 3 * x * x - 3 * y * y, -6 * x * y),  # A3y
    ]
    return np.stack([np.concatenate(c) for c in cols], 1) * _UNIT


def _tensor(p):
    gy, gx = np.gradient(p)
    return np.concatenate([uniform_filter(gx * gx, _WIN), uniform_filter(gx * gy, _WIN),
                           uniform_filter(gy * gy, _WIN)])


def _to_knob(x, y, n):
    mag = math.hypot(x, y)
    if mag < 1e-12:
        return (0.0, 0.0)
    return (mag, (math.degrees(math.atan2(y, x)) / n) % (360.0 / n))


def _apply(tem, k):
    tem.set(defocus_nm=float(k[0]))
    tem.aberrations(A1=_to_knob(k[1], k[2], 2), B2=_to_knob(k[3], k[4], 1),
                    A2=_to_knob(k[5], k[6], 3), A3=_to_knob(k[8], k[9], 4), Cs_um=float(k[7]))


def _knobs_now(tem):
    st = tem.state()
    ab = st.get("aberrations", {})

    def v(name, n):
        mag, ang = float(ab.get(name, 0.0)), float(ab.get(name + "a", 0.0))
        t = math.radians(ang * n)
        return mag * math.cos(t), mag * math.sin(t)

    a1, b2, a2, a3 = v("A1", 2), v("B2", 1), v("A2", 3), v("A3", 4)
    # Cs knob starts at 0 in this task; state() does not report it
    return np.array([float(st.get("defocus_nm", 0.0)), *a1, *b2, *a2, 0.0, *a3])


def _correct_ronch(tem, task):
    # ponytail: no wall-clock guard; the loop is bounded by the 150-acquisition budget (~10 s measured)
    budget = int(task.get("budget", 150))
    k = _knobs_now(tem)
    acq = 0

    def grab(kk):
        nonlocal acq
        _apply(tem, kk)
        acq += 1
        return np.asarray(tem.acquire().image, float)

    # angular calibration from the aperture disk (radius = aperture_mrad)
    kp = k.copy(); kp[0] += _PROBE_NM
    first = grab(kp)
    ys, xs = np.nonzero(first > 0)
    cy, cx = ys.mean(), xs.mean()
    rad_px = (float(task.get("target", {}).get("aperture_mrad", 45.0)) * 1e-3) / math.sqrt(len(ys) / math.pi)
    gy, gx = np.mgrid[0:first.shape[0]:_STEP, 0:first.shape[1]:_STEP]
    dx, dy = gx - cx, gy - cy
    r = np.hypot(dx, dy)
    m = (r >= _RMIN) & (r <= _RMAX)
    py, px = gy[m], gx[m]
    B = _hess_basis(dx[m] * rad_px, dy[m] * rad_px)

    def sample(p):
        return _tensor(p).reshape(3, *p.shape)[:, py, px].ravel()

    quiet = 0
    gp = sample(first)
    while acq + 2 <= budget:
        if gp is None:
            kp = k.copy(); kp[0] += _PROBE_NM
            gp = sample(grab(kp))
        km = k.copy(); km[0] -= _PROBE_NM
        gm = sample(grab(km))
        raw = np.linalg.lstsq(B, (gp - gm) / (4 * _S * _PROBE_NM * 10), rcond=None)[0]
        gp = None
        est = raw @ _CAL_A + _CAL_B          # measured residual, knob units
        k = k - _GAIN * est
        _apply(tem, k)
        # stop when the remaining correction is below ~pi/4 at 30 mrad, three times in a row
        quiet = quiet + 1 if float(np.abs(est * _PHASE).sum()) < _QUIET else 0
        if quiet >= 3:
            break
    return k


def _joint_fit(tem, target):
    """Vectorial joint fit. Returns (last measurement, its fit score, polish allowed), or None if it gave up."""
    v0, m0 = _find_good(tem)
    if v0 is None:
        return None

    # Estimate the 3x3 response Jacobian d(measured)/d(knob) with
    # three single-axis perturbations.
    cols = []
    for idx, step in ((0, DF_STEP), (1, A_STEP), (2, A_STEP)):
        c = _col(tem, v0, m0, idx, step)
        if c is None:
            return None
        cols.append(c)

    J = np.column_stack(cols)

    # fit_ctf defocus may have the opposite sign to the knob convention.
    sdf = 1.0 if J[0, 0] >= 0.0 else -1.0
    m_target = np.array([sdf * target, 0.0, 0.0], dtype=float)

    def solve(delta_m):
        try:
            return np.linalg.solve(J, delta_m)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(J, delta_m, rcond=None)[0]

    # Single joint correction. After every move the knob vector is read back, so a
    # clipped move is carried forward as what it really was.
    delta = solve(m_target - m0)
    _set_vec(tem, v0 + delta)
    v = _state_vec(tem)
    m, sc = _measure(tem)

    # If the first step landed in a poor-fit region, damp it once.
    if not _good(m, sc):
        _set_vec(tem, v0 + 0.5 * delta)
        v = _state_vec(tem)
        m, sc = _measure(tem)

    # One raw polish step only if the joint step landed far off; the calibrated polish does the rest.
    if _good(m, sc):
        r = m_target - m
        if abs(r[0]) > 10.0 or math.hypot(m[1], m[2]) > 5.0:
            _set_vec(tem, v + solve(r))
            m, sc = _measure(tem)
    if not _good(m, sc):
        return None
    return m, sc, sdf > 0


def align(tem, task):
    if task["id"] == "corrector-ronch":
        _correct_ronch(tem, task)
        return
    if task["id"] != "tem-focus-stig":
        return
    target = float(task["target"]["df_true_nm"])

    start = _state_vec(tem)
    last = _joint_fit(tem, target)
    if last is None:
        # Gave up or ended on a fit it cannot trust: restore the knobs as found and
        # run the slower, sturdier routine, then polish from a fresh measurement.
        _set_vec(tem, start)
        _baseline_focus(tem, target)
        _polish(tem, target)
    elif last[2]:
        _polish(tem, target, last[0], last[1])
