"""TEM autofocus by beam-tilt image shift (self-calibrating). Written by the P2 factory (Claude Opus 5.5), see RESULTS.md.

Physics: tilting the illumination by +-t moves the image of a defocused specimen by +-df*t (specimen plane), so the
shift between the two frames is 2*t*df. The skill does not assume the image rotation or the sign: it measures the
shift vector at the start focus and again after a known focus step, which gives the response vector k (nm of shift
per nm of focus) directly, then solves for the focus that zeroes the shift. A finer pass at a larger tilt removes the
residual. Only vendor AutoScript calls and numpy are used; no LLM, no twin-only calls.
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Bring the objective lens to Gaussian focus in TEM imaging with the beam-tilt (Koster) method: "
                        "phase-correlate frames taken at +-beam tilt, calibrate the shift-per-defocus response with "
                        "one known focus step, solve for zero shift, refine at a larger tilt.",
         "parameters": {"tilt_mrad": 4.0, "fine_tilt_mrad": 8.0, "step_um": 1.0, "size": 512, "exposure": 0.2}}


def _frame(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure)
    return im.data.astype(np.float64), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _shift(a, b):
    """(dx, dy, peak quality) in pixels that moves the content of a onto b (central half, Hann window)."""
    n = a.shape[0]
    c = slice(n // 4, 3 * n // 4)
    a, b = a[c, c], b[c, c]
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    k = r.shape[0]
    j, i = np.unravel_index(np.argmax(r), r.shape)

    def sub(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    dx = i + sub(r[j, i], r[j, (i - 1) % k], r[j, (i + 1) % k])
    dy = j + sub(r[j, i], r[(j - 1) % k, i], r[(j + 1) % k, i])
    dx = dx - k if dx > k / 2 else dx
    dy = dy - k if dy > k / 2 else dy
    quality = float(r.max() / (r.std() + 1e-12))
    return float(dx), float(dy), quality


def _tilt_pair(m, bt0, t, size, exposure):
    """Image shift (nm, 2-vector) between beam tilt +t and -t along the beam-tilt x axis, and the peak quality."""
    d = m.optics.deflectors
    d.beam_tilt = Point(bt0.x + t, bt0.y)
    a, px = _frame(m, size, exposure)
    d.beam_tilt = Point(bt0.x - t, bt0.y)
    b, _ = _frame(m, size, exposure)
    d.beam_tilt = bt0
    dx, dy, q = _shift(b, a)
    return np.array([dx * px, dy * px]), q


def _find_contrast(m, size, exposure, tries=4):
    """Move off a hole: the beam-tilt shift needs specimen texture."""
    for k in range(tries):
        a, _ = _frame(m, size, exposure)
        c = a[size // 4:-size // 4, size // 4:-size // 4]
        if c.mean() > 0 and c.std() / c.mean() > 0.01:
            return
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x + 1.0e-6 * (1 if k % 2 == 0 else -1), y=p.y + 0.7e-6))


def run(m, tilt_mrad=4.0, fine_tilt_mrad=8.0, step_um=1.0, size=512, exposure=0.2):
    f = m.optics.focusing.tem
    bt0 = m.optics.deflectors.beam_tilt
    t = tilt_mrad * 1e-3
    _find_contrast(m, size, exposure)
    z0 = float(f.defocus)
    s0, q0 = _tilt_pair(m, bt0, t, size, exposure)
    # known focus step, towards the side that keeps the shift small (|s| = 2 t |df|): try the step that reduces |s|
    step = step_um * 1e-6
    f.defocus = z0 + step
    s1, q1 = _tilt_pair(m, bt0, t, size, exposure)
    k = (s1 - s0) / (step * 1e9)                         # nm of image shift per nm of focus
    kk = float(k @ k)
    if not (0.25 * (2 * t) ** 2 < kk < 4 * (2 * t) ** 2):  # implausible response: fall back to the nominal 2t along s1-s0
        u = (s1 - s0) / max(np.linalg.norm(s1 - s0), 1e-9)
        k, kk = 2 * t * u, (2 * t) ** 2
    df0 = float(s0 @ k) / kk                             # nm: specimen is df0 away from focus at z0
    focus = z0 - df0 * 1e-9
    f.defocus = focus
    history = [{"lens_m": z0, "df_nm": df0, "q": q0}]
    # refinement passes at a larger tilt (response scales with tilt)
    tf = fine_tilt_mrad * 1e-3
    kf = k * (tf / t)
    for _ in range(3):
        s, q = _tilt_pair(m, bt0, tf, size, exposure)
        r = float(s @ kf) / float(kf @ kf)
        history.append({"lens_m": focus, "df_nm": r, "q": q})
        focus -= r * 1e-9
        f.defocus = focus
        if abs(r) < 10:
            break
    return {"defocus_m": float(focus), "history": history}
