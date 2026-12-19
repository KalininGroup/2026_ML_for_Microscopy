# SKILL
"""TEM autofocus by beam-tilt image shift: drift-cancelling triples, validated response, full-vector convergence.

Shift between beam tilts +t and -t is 2*t*df. The response vector k (nm shift per nm focus, at unit 2t) is measured,
checked against its nominal length, and updated during refinement. Only vendor calls and numpy are used.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Bring the objective lens to Gaussian focus with the beam-tilt (Koster) method: "
                        "drift-cancelling +t/-t/+t triples, response calibrated by a known focus step and validated "
                        "against 2t, refinement at a larger tilt until the whole shift vector vanishes.",
         "parameters": {"tilt_mrad": 4.0, "fine_tilt_mrad": 8.0, "step_um": 0.6, "size": 512, "exposure": 0.2}}

Q_MIN = 12.0


def _frame(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure)
    return im.data.astype(np.float64), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _shift(a, b):
    """(vector in px moving a onto b, peak quality); central half, Hann window, phase correlation."""
    n = a.shape[0]
    c = slice(n // 4, 3 * n // 4)
    a, b = a[c, c], b[c, c]
    k = a.shape[0]
    w = np.outer(np.hanning(k), np.hanning(k))
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    j, i = np.unravel_index(np.argmax(r), r.shape)

    def sub(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    dx = i + sub(r[j, i], r[j, (i - 1) % k], r[j, (i + 1) % k])
    dy = j + sub(r[j, i], r[(j - 1) % k, i], r[(j + 1) % k, i])
    dx = dx - k if dx > k / 2 else dx
    dy = dy - k if dy > k / 2 else dy
    return np.array([float(dx), float(dy)]), float(r.max() / (r.std() + 1e-12))


def _measure(m, bt0, t, size, exposure):
    """Shift / 2t (nm, vector of length about |defocus|), quality, drift per frame (nm)."""
    d = m.optics.deflectors
    try:
        d.beam_tilt = Point(bt0[0] + t, bt0[1])
        a, px = _frame(m, size, exposure)
        d.beam_tilt = Point(bt0[0] - t, bt0[1])
        b, _ = _frame(m, size, exposure)
        d.beam_tilt = Point(bt0[0] + t, bt0[1])
        c, _ = _frame(m, size, exposure)
    finally:
        d.beam_tilt = Point(bt0[0], bt0[1])
    s1, q1 = _shift(b, a)
    s2, q2 = _shift(b, c)
    s = 0.5 * (s1 + s2) * px / (2 * t)
    drift = float(np.linalg.norm(s2 - s1)) * px / 2
    return s, min(q1, q2), drift


def _contrast(a):
    n = a.shape[0]
    c = a[n // 4:-n // 4, n // 4:-n // 4]
    return float(c.std() / c.mean()) if c.mean() > 0 else 0.0


def _settle(m, size, exposure):
    a, _ = _frame(m, size, exposure)
    for _ in range(5):
        b, _ = _frame(m, size, exposure)
        s, q = _shift(a, b)
        if q > Q_MIN and np.linalg.norm(s) < 0.5:
            break
        a = b


def run(m, tilt_mrad=4.0, fine_tilt_mrad=8.0, step_um=0.6, size=512, exposure=0.2):
    f = m.optics.focusing.tem
    bt = m.optics.deflectors.beam_tilt
    bt0 = (float(bt.x), float(bt.y))
    t, tf = tilt_mrad * 1e-3, fine_tilt_mrad * 1e-3
    z0 = float(f.defocus)
    log = []

    def meas(z_nm, tilt, label):
        f.defocus = z0 + z_nm * 1e-9
        s, q, dr = _measure(m, bt0, tilt, size, exposure)
        if q < Q_MIN:
            s, q, dr = _measure(m, bt0, tilt, size, 3 * exposure)
        log.append((label, round(z_nm, 1), round(float(s[0]), 1), round(float(s[1]), 1), round(q, 1), round(dr, 3)))
        print("%s z=%.1f s/2t=(%.1f, %.1f) q=%.1f drift=%.3f nm" % log[-1])
        return s, q

    # 1. find an area whose texture correlates
    p = m.specimen.stage.position
    x0, y0 = float(p.x), float(p.y)
    offsets = [(0, 0), (1, 0.7), (-1, 0.7), (-0.7, -1), (0.7, -1), (2, 0), (0, 2), (-2, 0), (0, -2)]
    s0, q0 = None, 0.0
    for n, (ox, oy) in enumerate(offsets):
        if n:
            m.specimen.stage.absolute_move(StagePosition(x=x0 + ox * 1e-6, y=y0 + oy * 1e-6))
        a, px = _frame(m, size, exposure)
        c = _contrast(a)
        print("area %d contrast=%.4f px=%.4f nm" % (n, c, px))
        if c < 0.01:
            continue
        if n:
            _settle(m, size, exposure)
        s0, q0 = meas(0.0, t, "start")
        if q0 >= Q_MIN:
            break
    if s0 is None:
        s0, q0 = meas(0.0, t, "start")

    # 2. response vector: nominal length is 1 in these units
    def calibrate(zc, sc, tilt, steps):
        best = None
        for st in steps:
            s, q = meas(zc + st, tilt, "cal")
            k = (s - sc) / st
            err = abs(float(np.linalg.norm(k)) - 1.0) + (1.0 if q < Q_MIN else 0.0)
            print("  k=(%.3f, %.3f) |k|=%.3f" % (k[0], k[1], np.linalg.norm(k)))
            if best is None or err < best[0]:
                best = (err, k)
            if err < 0.15:
                break
        err, k = best
        length = float(np.linalg.norm(k))
        if err > 0.3 and length > 1e-6:
            k = k / length
        return k

    h = step_um * 1e3
    k = calibrate(0.0, s0, t, (h, -h, 1.7 * h, -1.7 * h))
    z = -float(s0 @ k) / max(float(k @ k), 1e-6)
    z = float(np.clip(z, -4500, 4500))

    # 3. refine; converge on the whole vector so that a wrong k cannot hide a residual
    zp, sp = 0.0, s0
    best = None
    ok = False
    for it in range(9):
        s, q = meas(z, tf, "fine")
        res = float(np.linalg.norm(s))
        if q >= Q_MIN and (best is None or res < best[0]):
            best = (res, z, s)
        if q >= Q_MIN and abs(z - zp) > 150:
            kn = (s - sp) / (z - zp)
            if abs(float(np.linalg.norm(kn)) - 1.0) < 0.15:
                k = kn
        if it in (3, 6) and res > 25:
            k = calibrate(z, s, tf, (300.0, -300.0, 500.0))
        r = float(s @ k) / max(float(k @ k), 1e-6)
        zp, sp = z, s
        z = float(np.clip(z - r, -4500, 4500))
        if q >= Q_MIN and res < 20:
            ok = True
            break
    if not ok and best is not None:
        z = best[1] - float(best[2] @ k) / max(float(k @ k), 1e-6)
    focus = z0 + z * 1e-9
    f.defocus = focus
    m.optics.deflectors.beam_tilt = Point(bt0[0], bt0[1])
    print("final z=%.1f nm converged=%s k=(%.3f, %.3f)" % (z, ok, k[0], k[1]))
    return {"defocus_m": float(focus), "converged": bool(ok), "n_measurements": len(log)}
