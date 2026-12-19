"""Column alignments measured from image shifts: objective aperture and stigmator centring.

Both are the standard operator alignments of a ZEISS column (aperture wobble alignment,
stigmator centring), done here from frames the controller takes anyway or one extra frame.
Only Get/Set/Grab are used; the shift between two frames comes from cross-correlation.

  aperture   An off-axis aperture tilts the beam: the image moves when the focus changes,
             shift = K r dWD (K: 2 x 2 response, r: residual alignment in %), and coma blurs it.
             The coarse focus pair (+-6 um) gives dWD and the shift, so r = K^-1 shift / dWD.
  stigmator  An off-centre stigmator deflects the beam: the image moves when the stigmator
             changes, shift_x = kq_x * stig_x * q_x (q: residual centring in %), per axis.
             One frame after the stigmator move, at the WD and pixel of the last frame before it,
             gives the shift for the stigmator change; q = shift / (kq * d_stig).

K and kq are tool constants in the instrument profile (`aperture_shift_m_per_m_per_pct`,
`stig_centring_m_per_pct2`), measured from images with `calibrate` below.
"""
from __future__ import annotations

import numpy as np

from sem_s1.scope import Scope

ALIGN_LIMIT_PCT = 100.0              # AP_APERTURE_ALIGN_* / AP_STIG_ALIGN_* range


def image_shift(ref: np.ndarray, mov: np.ndarray, blur_px: float = 1.5) -> np.ndarray:
    """Displacement (dx, dy) in px of the content of `mov` relative to `ref`.

    Cross-correlation of the windowed, low-pass filtered frames, sub-pixel peak from a parabola
    through the three samples around the maximum on each axis.
    """
    def prep(im):
        im = np.asarray(im, float)
        if im.ndim == 3:
            im = im.mean(axis=2)
        im = im - im.mean()
        wy, wx = np.hanning(im.shape[0]), np.hanning(im.shape[1])
        return im * wy[:, None] * wx[None, :]
    a, b = prep(ref), prep(mov)
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    lp = np.exp(-2 * (np.pi * blur_px) ** 2 * (fx ** 2 + fy ** 2))   # Gaussian blur of both frames
    c = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a)) * lp ** 2).real
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)

    def sub(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if d >= 0 else 0.5 * (cm - cp) / d
    ny, nx = c.shape
    dy = iy + sub(c[iy - 1, ix], c[iy, ix], c[(iy + 1) % ny, ix])
    dx = ix + sub(c[iy, ix - 1], c[iy, ix], c[iy, (ix + 1) % nx])
    dy = dy - ny if dy > ny / 2 else dy
    dx = dx - nx if dx > nx / 2 else dx
    return np.array([dx, dy])


def _pair_shift_m(f1, f2) -> np.ndarray:
    (im1, _, px1), (im2, _, px2) = f1, f2
    if px1 != px2:
        raise ValueError("frames at different pixel sizes")
    return image_shift(im1, im2) * px1


def _get2(scope: Scope, prefix: str) -> np.ndarray:
    return np.array([scope.get(prefix + "X"), scope.get(prefix + "Y")])


def _set2(scope: Scope, prefix: str, xy) -> np.ndarray:
    xy = np.clip(np.asarray(xy, float), -ALIGN_LIMIT_PCT, ALIGN_LIMIT_PCT)
    scope.set(prefix + "X", float(xy[0]))
    scope.set(prefix + "Y", float(xy[1]))
    return xy


def align_aperture(scope: Scope, pair) -> np.ndarray:
    """Centre the objective aperture from a focus pair [(image, WD, pixel), (image, WD, pixel)].

    Returns the estimated residual misalignment (%) that was removed.
    """
    K = np.asarray(scope.tool["aperture_shift_m_per_m_per_pct"], float)
    dwd = pair[1][1] - pair[0][1]
    r = np.linalg.solve(K, _pair_shift_m(pair[0], pair[1]) / dwd)
    step = np.clip(r, -float(scope.tool.get("max_align_step_pct", 30.0)), float(scope.tool.get("max_align_step_pct", 30.0)))
    _set2(scope, "AP_APERTURE_ALIGN_", _get2(scope, "AP_APERTURE_ALIGN_") - step)
    return r


def align_stig_centre(scope: Scope, ref, stig_ref, stig_now) -> np.ndarray:
    """Centre the stigmator from a frame `ref` (image, WD, pixel) taken at stigmator `stig_ref`
    and one new frame at the same WD and pixel, now at stigmator `stig_now`.

    Axes whose stigmator changed by less than `stig_centre_min_step_pct` are left alone (the
    image barely moves for them). Returns the estimated residual centring (%) removed (0 if skipped).
    """
    scope.set_pixel(ref[2], scope.tool["focus_width_px"])
    scope.set_wd(ref[1])
    new = (scope.grab(), ref[1], ref[2])
    shift = _pair_shift_m(ref, new)
    kq = np.asarray(scope.tool["stig_centring_m_per_pct2"], float) * np.ones(2)
    ds = np.asarray(stig_now, float) - np.asarray(stig_ref, float)
    ok = np.abs(ds) >= float(scope.tool.get("stig_centre_min_step_pct", 0.5))
    q = np.where(ok, shift / (kq * np.where(ok, ds, 1.0)), 0.0)
    step = np.clip(q, -float(scope.tool.get("max_align_step_pct", 30.0)), float(scope.tool.get("max_align_step_pct", 30.0)))
    _set2(scope, "AP_STIG_ALIGN_", _get2(scope, "AP_STIG_ALIGN_") - step)
    return q


def calibrate(scope: Scope, coarse_px_m: float, fine_px_m: float, half_um: float = 6.0,
              d_align: float = 5.0, d_stig: float = 3.0) -> dict:
    """Measure K and kq on a tool from images (9 frames); restores every setting it moves.

    K:  aperture-alignment steps of `d_align` % on each axis change the shift of a +-half_um focus pair.
    kq: a stigmator step `d_stig` % moves the image by kq * d_stig * (q + a); a centring step
        `d_align` % at that stigmator setting moves it by kq * stig * d_align.
    """
    w = scope.tool["focus_width_px"]
    wd0, ap0, sa0, st0 = scope.wd_now, _get2(scope, "AP_APERTURE_ALIGN_"), \
        _get2(scope, "AP_STIG_ALIGN_"), _get2(scope, "AP_STIG_")
    scope.record = []
    try:
        def pair_shift():
            scope.set_pixel(coarse_px_m, w)
            fr = []
            for o in (-half_um, half_um):
                scope.set_wd(wd0 + o * 1e-6)
                scope.grab()
                fr.append(scope.record[-1])
            scope.set_wd(wd0)
            return _pair_shift_m(*fr) / (2 * half_um * 1e-6)
        s0 = pair_shift()
        K = np.zeros((2, 2))
        for k in (0, 1):
            _set2(scope, "AP_APERTURE_ALIGN_", ap0 + d_align * np.eye(2)[k])
            K[:, k] = (pair_shift() - s0) / d_align
        _set2(scope, "AP_APERTURE_ALIGN_", ap0)

        def frame():
            scope.set_pixel(fine_px_m, w)
            scope.grab()
            return scope.record[-1]
        f0 = frame()
        st1 = st0 + d_stig
        _set2(scope, "AP_STIG_", st1)
        f1 = frame()
        _set2(scope, "AP_STIG_ALIGN_", sa0 + d_align)
        f2 = frame()
        kq = _pair_shift_m(f1, f2) / (st1 * d_align)
        q_eff = _pair_shift_m(f0, f1) / (kq * d_stig)
    finally:
        _set2(scope, "AP_APERTURE_ALIGN_", ap0)
        _set2(scope, "AP_STIG_ALIGN_", sa0)
        _set2(scope, "AP_STIG_", st0)
        scope.set_wd(wd0)
        scope.record = None
    return dict(aperture_shift_m_per_m_per_pct=K.tolist(), stig_centring_m_per_pct2=kq.tolist(),
                aperture_residual_pct=np.linalg.solve(K, s0).tolist(), stig_centre_residual_pct=q_eff.tolist())
