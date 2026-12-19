# SPDX-License-Identifier: CECILL-B
"""Fast, model-based final focus + stigmation at the final magnification ("differential blur" method).

Why this instead of maximising a sharpness metric
-------------------------------------------------
A sharpness metric (edge ratio, gradient energy, ...) is a noisy, specimen-dependent, flat-topped function of focus:
locating its maximum needs many frames and the value does not tell how far from focus we are. Here we measure the
BLUR ITSELF. For a Gaussian-like probe the image is specimen (x) blur kernel, so for two frames of the same field

    S_b(f) / S_a(f) = exp(-4 pi^2 f^T (C_b - C_a) f) * gain          (f = spatial frequency [cycles/px])

where S is the specimen-signal power spectrum and C the 2x2 blur covariance [px^2]. The specimen cancels: the log
ratio of two power spectra is a quadratic form in f whose least-squares fit gives the covariance CHANGE dC = C_b - C_a
(3 numbers) on any textured field. The signal power is taken as the CROSS-power Re(F1 F2*) of two frames at the
same setting, which has no noise bias (shot noise is independent between frames), so low-dose frames work.

Probe geometry (any round-aperture column, 2nd moments): blur B = alpha*(x I + A), x = focus - best focus,
A = [[ax, ay], [ay, -ax]] the astigmatism (a = (ax, ay) [m], a = G (stig - stig*), G an unknown 2x2 map). Then

    C(x) = k * ((x^2 + |a|^2) I + 2 x A) + c0,       k = (alpha / pixel)^2 [px^2 / m^2]

  * the isotropic part (tr C / 2) is EXACTLY a parabola in focus with vertex at the best focus (any distance);
  * a pair of frames at focus f0 +- d gives dC = 4 k d (x0 I + A): x0 (distance to best focus, with sign) AND the
    astigmatism vector a (with sign) from ONE pair, once k is known;
  * a triple (f0 - d, f0, f0 + d) also gives k (the curvature), i.e. the column's convergence angle: no prior.
  * two stigmator probes (stigX + h, stigY + h; one pair each) calibrate G (including the scan rotation of the
    stigmator axes), then stig* = stig - G^-1 a  (one Newton step, then a verification pair).

Sequence (every set() = 1 action; focus + stig + raster always in ONE set per point; frames are free):
  triple at the current focus (3)  ->  stigX probe pair (2)  ->  stigY probe pair (2)  ->  verify pair at the
  corrected focus/stig (2)  ->  [second verify if budget and residual > tol (2)]  ->  final set, raster restored (1).
  = 10 actions / ~18-20 reduced-area frames. Without astigmatism (residual < 0.3 px) the probes are skipped (6).

Each frame is a REDUCED-AREA raster (reduced=True, rsize ~35 %: ~8x faster than a full frame, ~8x less dose
outside the box) around the centred target; scan settings are restored in the final set. The depth-of-field step
comes from the panel (lensMeta 'DoF ~ 54.3 um') or a generic pixel/alpha estimate, and is re-tuned from the
measured k so that the probe frames are blurred by ~1.5 px (enough signal, structure survives).

No column-specific prior: everything is measured on the current column. numpy only.

API: fine_focus(scope, sess, roi_uv, roi_size_px, log, budget_actions=12, **opts) -> dict(focus, stigX, stigY,
curve, frames, actions, status, ...); blur_change(frames_a, frames_b, ...) is the measurement primitive.
"""
from __future__ import annotations

import math
import re

import numpy as np

TWO_PI2 = 4.0 * math.pi ** 2


# ---- helpers ---------------------------------------------------------------------------------------------------------

def res_step(scope):
    try:
        return max(1, int(round(1024 / int(str(scope.cur.get('res', '1024x768')).lower().split('x')[0]))))
    except (ValueError, TypeError, ZeroDivisionError):
        return 1


def panel_dof(ro):
    """Depth of field [m] from the panel text (lensMeta '... DoF ~ 54.3 um'), or None."""
    p = (ro or {}).get('panel') or {}
    txt = ' '.join(str(v) for v in p.values()) if isinstance(p, dict) else str(p)
    m = re.search(r'DoF\D{0,6}?([0-9]+(?:\.[0-9]+)?)\s*(nm|\u00b5m|um|mm)', txt)
    if not m:
        return None
    return float(m.group(1)) * {'nm': 1e-9, '\u00b5m': 1e-6, 'um': 1e-6, 'mm': 1e-3}[m.group(2)]


def changed_box(a, b, min_frac=0.5):
    """Bounding box (y0, y1, x0, x1) of the rows/columns where >= min_frac of the pixels differ (the re-scanned
    reduced area), or None."""
    d = np.asarray(a) != np.asarray(b)
    rows = np.where(d.mean(1) >= min_frac)[0]
    cols = np.where(d.mean(0) >= min_frac)[0]
    if len(rows) < 16 or len(cols) < 16:
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _phase_shift(F0, F1, n, smooth=0.15):
    """Shift (dy, dx) [px] of frame 1 relative to frame 0 from lists of rfft2 spectra (phase correlation,
    low-pass weighted against noise, parabolic sub-pixel peak). Ported from fine_focus_lit.py."""
    X = sum(a * np.conj(b) for a, b in zip(F0, F1))
    fy = np.fft.fftfreq(n[0])[:, None]
    fx = np.fft.rfftfreq(n[1])[None, :]
    wgt = np.exp(-(fx ** 2 + fy ** 2) / (2 * smooth ** 2))
    R = X / (np.abs(X) + 1e-30) * wgt
    r = np.fft.irfft2(R, s=n)
    i, j = np.unravel_index(int(np.argmax(r)), r.shape)

    def sub(m1, c0, p1):
        den = m1 - 2 * c0 + p1
        return 0.0 if abs(den) < 1e-30 else 0.5 * (m1 - p1) / den
    di = sub(r[i - 1, j], r[i, j], r[(i + 1) % n[0], j])
    dj = sub(r[i, j - 1], r[i, j], r[i, (j + 1) % n[1]])
    dy = ((i + n[0] // 2) % n[0] - n[0] // 2) + di
    dx = ((j + n[1] // 2) % n[1] - n[1] // 2) + dj
    _phase_shift.peak_snr = float((r[i, j] - r.mean()) / (r.std() + 1e-300))
    return -float(dy), -float(dx)


def _hann2(h, w):
    return np.outer(np.hanning(h), np.hanning(w))


class Spectrum:
    """Binned cross-power spectrum of >= 2 frames of the same field and setting (noise-bias free)."""

    def __init__(self, crops, block=4, register=True, reg_snr=9.0):
        crops = [np.asarray(c, np.float64) for c in crops]
        # first differences (whitens the ~1/f^2 specimen spectrum: less window leakage, no ratio saturation above
        # ~2 px^2); the |2 sin(pi f)|^2 factor is the same in every spectrum and cancels in the ratios
        h, w = crops[0].shape[0] - 1, crops[0].shape[1] - 1
        win = _hann2(h, w)
        G = []
        for c in crops:
            gx = np.diff(c, axis=1)[:h, :]
            gy = np.diff(c, axis=0)[:, :w]
            G.append([np.fft.rfft2((gx - gx.mean()) * win), np.fft.rfft2((gy - gy.mean()) * win)])
        # register every frame to the first (live frames drift 1-7 px between frames: an unregistered cross-power
        # loses cos(2 pi f.d) and looks like 40 px^2 of extra blur)
        self.shifts = [(0.0, 0.0)]
        if register and len(G) > 1:
            fy0 = np.fft.fftfreq(h)[:, None]
            fx0 = np.fft.rfftfreq(w)[None, :]
            for i in range(1, len(G)):
                dy, dx = _phase_shift(G[0], G[i], (h, w))
                if _phase_shift.peak_snr < reg_snr or max(abs(dy), abs(dx)) > 0.25 * min(h, w):
                    dy = dx = 0.0                        # no reliable correlation peak (pure noise): leave as is
                if abs(dy) > 0.05 or abs(dx) > 0.05:
                    ramp = np.exp(2j * math.pi * (fx0 * dx + fy0 * dy))
                    G[i] = [F * ramp for F in G[i]]
                self.shifts.append((dy, dx))
        Fs = [[np.fft.fftshift(F, axes=0) for F in g] for g in G]
        n = len(Fs)
        X = np.zeros(Fs[0][0].shape)
        cnt = 0
        for i in range(n):
            for j in range(i + 1, n):
                X += sum(np.real(a * np.conj(b)) for a, b in zip(Fs[i], Fs[j]))
                cnt += 1
        X /= max(cnt, 1)
        if n >= 2:
            N = np.mean([sum(np.abs(a - b) ** 2 for a, b in zip(Fs[i], Fs[i + 1])) / 2.0 for i in range(n - 1)],
                        axis=0)
        else:
            N = np.zeros_like(X)
        Fs = [g[0] for g in Fs]
        fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None] * np.ones((1, Fs[0].shape[1]))
        fx = np.fft.rfftfreq(w)[None, :] * np.ones((h, 1))
        b = int(block)
        H, Wd = (X.shape[0] // b) * b, (X.shape[1] // b) * b

        def blk(a):
            return a[:H, :Wd].reshape(H // b, b, Wd // b, b).mean(axis=(1, 3)).ravel()
        self.X, self.N = blk(X), blk(N)
        self.grid = (H // b, Wd // b)
        self.fx2, self.fxy, self.fy2 = blk(fx * fx), blk(fx * fy), blk(fy * fy)
        self.fr = np.sqrt(self.fx2 + self.fy2)
        # power-weighted frequency moments per bin (where the power actually is: lattice / line spectra are peaked
        # inside a bin, and the uniform bin mean of fx*fy would misplace them)
        P = np.maximum(X, 0.0)
        self.P = blk(P)
        self.Pm = (blk(P * fx * fx), blk(P * fx * fy), blk(P * fy * fy))
        self.m = b * b
        self.npairs = cnt
        self.n = n
        self.shape = (h, w)
        # sd of the bin mean of the cross power: var(Re F1F2*) ~ (S N + N^2/2) per frequency, / m per bin, / pairs
        self.sd = np.sqrt((np.maximum(self.X, 0) * self.N + self.N ** 2 / 2.0) / (self.m * max(cnt, 1)))
        self.fmin = 3.0 / min(h, w)


def _smooth_snr(sp):
    g = sp.grid
    X = sp.X.reshape(g)
    sd = sp.sd.reshape(g)
    p = np.pad(X, 1, mode='edge')
    q = np.pad(sd ** 2, 1, mode='edge')
    Xs = sum(p[i:i + g[0], j:j + g[1]] for i in range(3) for j in range(3)) / 9.0
    vs = sum(q[i:i + g[0], j:j + g[1]] for i in range(3) for j in range(3)) / 81.0
    return (Xs / np.sqrt(vs + 1e-300)).ravel() / 3.0       # /3: per-bin SNR scale (the mean has 3x less noise)


def _contiguous(ok, sp, f_seed=0.08):
    """Keep only significant bins connected (8-neighbour) to the significant low-frequency region: isolated
    high-frequency survivors are noise / aliasing."""
    g = sp.grid
    m = ok.reshape(g)
    reach = m & (sp.fr.reshape(g) < max(f_seed, 3 * sp.fmin))
    if not reach.any():
        return ok & False
    for _ in range(max(g)):
        p = np.pad(reach, 1)
        grown = m & (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 2:] | p[2:, :-2] | p[2:, 1:-1]
                     | p[2:, 2:] | reach)
        if grown.sum() == reach.sum():
            break
        reach = grown
    return reach.ravel()


def blur_change(sa, sb, snr=6.0, min_bins=16, err_inflate=2.0):
    """Covariance change dC = C_b - C_a [native px^2] from two Spectrum objects of the same field.

    Weighted LS of log(X_b / X_a) = c - 4 pi^2 (dxx fx^2 + 2 dxy fx fy + dyy fy^2) over bins where both cross
    powers exceed ``snr`` sd. Returns dict(ok, D (2x2), cov (3x3 of dxx, dxy, dyy), n, gain) .
    """
    # bin selection on a 3x3-bin smoothed SNR: selecting on the noisy value itself keeps upward fluctuations near
    # the cut-off and biases the ratio towards 1 (blur change underestimated by ~25 % at low dose)
    ok = (_smooth_snr(sa) > snr) & (_smooth_snr(sb) > snr) & (sa.X > sa.sd) & (sb.X > sb.sd) & (sa.fr > sa.fmin) \
        & (sa.fr < 0.45)
    ok = _contiguous(ok, sa)
    n = int(ok.sum())
    if n < min_bins:
        return dict(ok=False, n=n, reason='too few informative frequencies')
    y = np.log(sb.X[ok] / sa.X[ok])
    var = (sa.sd[ok] / sa.X[ok]) ** 2 + (sb.sd[ok] / sb.X[ok]) ** 2 + 1e-4
    w = 1.0 / var
    den = sa.P[ok] / (sa.X[ok]) + sb.P[ok] / (sb.X[ok])            # normalise each spectrum (blur changes power)
    mom = []
    for ma_, mb_, uni in zip(sa.Pm, sb.Pm, (sa.fx2, sa.fxy, sa.fy2)):
        v = (ma_[ok] / sa.X[ok] + mb_[ok] / sb.X[ok]) / np.where(den > 0, den, 1.0)
        mom.append(np.where(den > 0, v, uni[ok]))
    A = np.column_stack([np.ones(n), -TWO_PI2 * mom[0], -2 * TWO_PI2 * mom[1], -TWO_PI2 * mom[2]])
    sw = np.sqrt(w)
    # one robust re-weighting pass (outlier bins: edges of the window, aliasing, specimen non-stationarity)
    for it in range(2):
        sol, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = (y - A @ sol) * np.sqrt(w)
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        t = r / (4.685 * s)
        rw = np.where(np.abs(t) < 1, (1 - t * t) ** 2, 0.0)
        sw = np.sqrt(w * rw)
    sol, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    res = (y - A @ sol) * sw
    dof = max(1, int((sw > 0).sum()) - 4)
    s2 = float(np.sum(res ** 2) / dof)
    try:
        # x err_inflate^2: formal errors were optimistic on real frames (drift, non-white noise)
        cov = np.linalg.inv((A * sw[:, None]).T @ (A * sw[:, None])) * max(s2, 1.0) * err_inflate ** 2
    except np.linalg.LinAlgError:
        return dict(ok=False, n=n, reason='singular fit')
    c, dxx, dxy, dyy = (float(v) for v in sol)
    return dict(ok=True, D=np.array([[dxx, dxy], [dxy, dyy]]), cov=cov[1:, 1:], n=n, gain=math.exp(c), chi2=s2)


def iso_aniso(D):
    """(isotropic part tr/2, anisotropic 2-vector ((dxx - dyy)/2, dxy)) of a symmetric 2x2."""
    return 0.5 * (D[0, 0] + D[1, 1]), np.array([0.5 * (D[0, 0] - D[1, 1]), D[0, 1]])


def _iso_aniso_sd(cov):
    J_iso = np.array([0.5, 0.0, 0.5])
    J_ax = np.array([0.5, 0.0, -0.5])
    J_ay = np.array([0.0, 1.0, 0.0])
    f = lambda J: math.sqrt(max(float(J @ cov @ J), 0.0))  # noqa: E731
    return f(J_iso), math.hypot(f(J_ax), f(J_ay))




# ---- main ------------------------------------------------------------------------------------------------------------

class _Done(Exception):
    pass


def fine_focus(scope, sess=None, roi_uv=None, roi_size_px=None, log=print, budget_actions=12, n_avg=2, stig=True,
               stig_probe=0.15, zoom=2.5, reduced=True, rsize=None, dof=None, alpha_guess=4e-3, target_blur_px=1.5,
               tol_px=0.3, max_stig_step=0.6, block=4, snr=6.0, probe_final_px=2.5, meas_dose=6e-5, max_frame_s=0.6, min_info=40, max_avg=6, max_sd_px=1.0, restore=True, final_frame=False, min_mag=None, **_ignored):
    """Final focus + stigmation from blur measurements (module doc). Starts at the current focus / stig / mag.

    Stage A at mag / ``zoom`` (blur in px smaller, more structure): triple -> best focus, astigmatism, convergence;
    two stigmator probe pairs -> stigmator map G; corrected focus + stig. Stage B at the final mag: verification
    pairs with Newton corrections until the residual blur is below ``tol_px``. Everything is in physical units
    (focus offset and astigmatism in metres, G in m per stig unit), so stage A transfers exactly to stage B.

    Args:
        scope: hunt_common.Scope (set / frame / cur / has / clip / lim / frames). sess: the session (scope.s).
        roi_uv, roi_size_px: target position / size [1024-grid px] (default centre / 200 px). Measurements use a
            centred reduced-area raster when the target is near the centre, else a crop around the ROI.
        budget_actions: max set() calls including the final restoring set (12 recommended; >= 6 for focus only).
        zoom: stage-A demagnification (1 = everything at the final mag).
        stig_probe: first stigmator probe step (x3 once when the response is below 0.4 px).
        dof: focus-step override [m]; default from the panel DoF (alpha = pixel / DoF) else ``alpha_guess``.
    Returns dict(focus, stigX, stigY, status, curve, frames, actions, alpha, pred_sigma_px, G, ...).
    """
    sess = sess or scope.s
    cur = lambda k: float(scope.cur.get(k) or 0.0)  # noqa: E731
    has_stig = bool(stig and scope.has('stigX') and scope.has('stigY'))
    ro = getattr(scope, 'last_ro', None) or sess.readouts()
    pix_f = float(ro['pixel'])
    m_f = float(ro.get('mag') or cur('mag'))
    Kf = pix_f * m_f
    st = res_step(scope)
    roi_uv = (511.5, 383.5) if roi_uv is None else (float(roi_uv[0]), float(roi_uv[1]))
    roi_size_px = float(roi_size_px or 200.0)
    f0 = cur('focus')
    s0 = np.array([cur('stigX'), cur('stigY')]) if has_stig else np.zeros(2)
    orig = {k: scope.cur.get(k) for k in ('reduced', 'rsize', 'mag', 'dwell') if scope.has(k)}
    n_act = [0]
    frames0 = scope.frames
    curve = []
    d_panel = dof or panel_dof(ro)
    alpha0 = pix_f / d_panel if d_panel else alpha_guess

    off = max(abs(roi_uv[0] - 511.5) / 1024, abs(roi_uv[1] - 383.5) / 768)
    raster = {}
    use_red = bool(reduced and scope.has('reduced') and scope.has('rsize') and off < 0.25)
    if use_red:
        need = 100 * max(2 * off + max(1.2 * roi_size_px, 200) / 768, 0.30)
        r = rsize if rsize is not None else min(max(need, 30.0), 60.0)
        raster = dict(reduced=True, rsize=scope.clip('rsize', float(round(r))))
    lo_m = scope.lim('mag')[0] if scope.has('mag') else None
    if min_mag is not None and lo_m is not None:   # caller limit on zoom-out (target must stay visible)
        lo_m = max(float(lo_m), float(min_mag))
    m_c = m_f / zoom if (zoom and zoom > 1 and scope.has('mag')) else m_f
    if lo_m:
        m_c = max(m_c, float(lo_m))
    state = dict(box=None, raster_on=False)

    def pix_at(m):
        return Kf / m

    cur_I = ro.get('probeCurrent')
    dwell0 = cur('dwell') if scope.has('dwell') else None

    def dwell_for(m):
        """Measurement dwell: dose ``meas_dose`` per native pixel (never below the current dwell), frame time of the
        reduced raster <= ``max_frame_s``. None when not applicable."""
        if not (meas_dose and dwell0 and cur_I and cur_I > 0):
            return None
        dw = meas_dose * (pix_at(m) * st) ** 2 / float(cur_I)
        frac = (float(raster['rsize']) / 100.0) ** 2 if raster else 1.0
        dw = min(dw, max_frame_s / (1.1 * (1024 // st) * (768 // st) * frac))
        return scope.clip('dwell', max(dwell0, dw))

    def roi_crop():
        """Tight square around the target inside the box (isolated target on a featureless background: the
        target carries all the signal, a big field adds only noise)."""
        if state['box'] is None:
            return None
        y0, y1, x0, x1 = state['box']
        half = max(32.0, 1.6 * roi_size_px) * 1.0
        if 2 * half > 0.7 * min(y1 - y0, x1 - x0):
            return None
        u, v = roi_uv
        c = (max(y0, int(v - half)), min(y1, int(v + half)), max(x0, int(u - half)), min(x1, int(u + half)))
        return c if min(c[1] - c[0], c[3] - c[2]) >= 48 else None

    def crop_of(img, box=None):
        if box is not None:
            y0, y1, x0, x1 = box
            a = np.asarray(img, np.float64)[y0:y1, x0:x1]
            o = (st - 1) // 2
            return a[o::st, o::st] if st > 1 else a
        if state['box'] is None:
            if use_red:
                rs = float(raster['rsize'])
                bw, bh = int(1024 // st * int(rs) // 100) * st, int(768 // st * int(rs) // 100) * st
                x0, y0 = (1024 - bw) // 2 // st * st, (768 - bh) // 2 // st * st
                state['box'] = (y0 + st, y0 + bh - st, x0 + st, x0 + bw - st)
            else:
                half = int(min(max(1.5 * roi_size_px, 128), 300))
                u, v = int(round(roi_uv[0])), int(round(roi_uv[1]))
                state['box'] = (max(0, v - half), min(768, v + half), max(0, u - half), min(1024, u + half))
        y0, y1, x0, x1 = state['box']
        a = np.asarray(img, np.float64)[y0:y1, x0:x1]
        o = (st - 1) // 2
        return a[o::st, o::st] if st > 1 else a

    def left():
        return budget_actions - n_act[0] - 1            # 1 reserved for the final restoring set

    def measure(focus, sxy=None, mag=None, tag=''):
        kv = {'focus': scope.clip('focus', float(focus))}
        if sxy is not None and has_stig:
            kv.update(stigX=scope.clip('stigX', float(sxy[0])), stigY=scope.clip('stigY', float(sxy[1])))
        if mag is not None:
            kv['mag'] = scope.clip('mag', float(mag))
            dw = dwell_for(kv['mag'])
            if dw is not None:
                kv['dwell'] = dw
        kv = {k: v for k, v in kv.items() if abs(cur(k) - v) > 1e-15 * max(1.0, abs(v))}
        if raster and not state['raster_on']:
            kv.update(raster)
            state['raster_on'] = True
        if kv:
            scope.set(**kv)
            n_act[0] += 1
        imgs = [scope.frame()[0] for _ in range(max(2, state.get('n_avg', n_avg)))]
        if use_red and state['box'] is None:
            b = changed_box(imgs[0], imgs[1])
            if b is not None and (b[1] - b[0]) >= 32 and (b[3] - b[2]) >= 32:
                state['box'] = (b[0] + st, b[1] - st, b[2] + st, b[3] - st)
        while True:
            specs = {'box': Spectrum([crop_of(im) for im in imgs], block=block)}
            rc = roi_crop()
            if rc is not None:
                specs['roi'] = Spectrum([crop_of(im, rc) for im in imgs],
                                        block=2 if min(rc[1] - rc[0], rc[3] - rc[2]) < 160 * st else block)
            info = max(int(np.sum((sp.X > snr * sp.sd) & (sp.fr > sp.fmin))) for sp in specs.values())
            # low signal (low dose / featureless field): more frames are free in actions, cheap in reduced raster
            if info >= min_info or len(imgs) >= max_avg:
                break
            imgs += [scope.frame()[0] for _ in range(2)]
            state['n_avg'] = len(imgs)
        m = dict(f=cur('focus'), sx=cur('stigX') if has_stig else None, sy=cur('stigY') if has_stig else None,
                 mag=cur('mag') if scope.has('mag') else m_f, tag=tag, spec=specs)
        curve.append(m)
        return m

    def bc(ma, mb):
        """blur_change on the common crops of two measurements; the one with the smallest uncertainty."""
        best = None
        for key in ma['spec']:
            if key not in mb['spec']:
                continue
            r = blur_change(ma['spec'][key], mb['spec'][key], snr=snr)
            if r['ok']:
                r['u'] = math.sqrt(max(float(np.trace(r['cov'])), 0.0))
                r['crop'] = key
                if best is None or r['u'] < best['u']:
                    best = r
        return best or dict(ok=False, reason='no informative frequencies in any crop', n=0)

    def pair_eval(ma, mb, kap):
        """Pair at f -+ d (same stig, mag): x = pair centre - best focus [m], a = astig vector [m], their sds."""
        r = bc(ma, mb)
        if not r['ok']:
            return None
        k = kap / pix_at(ma['mag']) ** 2 * 1.0
        D = r['D'] * st * st
        iso, an = iso_aniso(D)
        siso, san = _iso_aniso_sd(r['cov'] * st ** 4)
        dd = (mb['f'] - ma['f']) / 2.0
        sk = math.sqrt(k)
        if sk * san / (4 * k * abs(dd)) > max_sd_px or sk * siso / (4 * k * abs(dd)) > max_sd_px:
            # e.g. a pure line texture: the blur along the lines is not measurable -> no confident wrong answer
            log(f'  ff pair {ma["tag"]}: blur change not determined (sd > {max_sd_px} px, crop {r.get("crop")})')
            return None
        return dict(x=iso / (4 * k * dd), a=an / (4 * k * dd), sx=siso / (4 * k * abs(dd)),
                    sa=san / (4 * k * abs(dd)), fc=(ma['f'] + mb['f']) / 2, n=r['n'], sk=math.sqrt(k))

    out = dict(status='failed')
    kap = None
    fb = f0
    s_best = s0.copy()
    a0 = np.zeros(2)
    a0_sd = 0.0
    G = None
    fests = []

    def fuse():
        w = np.array([1.0 / v for _, v in fests])
        return float(np.sum(w * np.array([f for f, _ in fests])) / np.sum(w))
    pred = None
    mag_c = m_c
    try:
        # ---- A1. triple at the coarse mag: convergence (kap = alpha^2), best focus, astigmatism ---------------
        delta = target_blur_px * pix_at(mag_c) / alpha0
        for attempt in range(3):
            if left() < 3 + 2:
                break
            mm = measure(f0 - delta, s0, mag_c, 'tri-')
            m0 = measure(f0, None, None, 'tri0')
            mp = measure(f0 + delta, None, None, 'tri+')
            rm, rp = bc(m0, mm), bc(m0, mp)
            if rm['ok'] and rp['ok']:
                qm = iso_aniso(rm['D'] * st * st)[0]
                qp = iso_aniso(rp['D'] * st * st)[0]
                sq = math.hypot(_iso_aniso_sd(rm['cov'] * st ** 4)[0], _iso_aniso_sd(rp['cov'] * st ** 4)[0])
                kk = (qm + qp) / (2 * delta ** 2)
                log(f'  ff triple at {mag_c:.0f}x, step {delta * 1e6:.1f} um: q- {qm:+.3f} q+ {qp:+.3f} px^2 '
                    f'(sd {sq:.3f}) -> alpha {math.sqrt(max(kk, 0)) * pix_at(mag_c) * 1e3:.2f} mrad')
                if kk > 0 and qm + qp > 3 * sq:
                    kap = kk * pix_at(mag_c) ** 2
                    pe = pair_eval(mm, mp, kap)
                    if pe is not None:
                        fb, a0, a0_sd = pe['fc'] - pe['x'], pe['a'], pe['sa']
                        fests.append((fb, pe['sx'] ** 2 + 1e-24))
                        break
                    kap = None
                why = 'curvature below noise'
            else:
                why = f"no signal ({rm.get('reason') or rp.get('reason')})"
            # zoom out (more structure in the field, blur in px / zoom; the step keeps its px blur), at the lowest
            # mag a larger step instead
            zf = max(zoom, 2.0)
            if lo_m is None or mag_c / zf >= float(lo_m):
                mag_c /= zf
                delta *= zf
            else:
                delta *= 2.0
            log(f'  ff triple failed ({why}); retry at {mag_c:.0f}x, step {delta * 1e6:.1f} um')
        if kap is None:
            out.update(status='no-curvature', reason='blur curvature not measurable')
            raise _Done()
        alpha = math.sqrt(kap)
        skc = alpha / pix_at(mag_c)
        delta = target_blur_px / skc
        log(f'  ff A: best focus {fb * 1e3:.5f} mm ({(f0 - fb) * 1e6:+.1f} um at start), astig '
            f'{np.linalg.norm(a0) * 1e6:.1f} um ({np.linalg.norm(a0) * alpha / pix_f:.2f} px at final mag), '
            f'alpha {alpha * 1e3:.2f} mrad')
        # ---- A2. stigmator map from two probe pairs ----------------------------------------------------------
        skf = alpha / pix_f
        if has_stig and np.linalg.norm(a0) * skf > 0.5 * tol_px and left() >= 4:
            # probes at the final mag when its blur stays measurable (better sensitivity), else at the coarse mag
            # (only when the coarse level was not itself a fallback: then the final mag likely lacks signal)
            mag_p = m_f if (np.linalg.norm(a0) * skf < probe_final_px and mag_c >= m_c * 0.99) else mag_c
            skp = alpha / pix_at(mag_p)
            dp = target_blur_px / skp
            h = float(stig_probe)
            cols, sig = [], []
            for ax in (0, 1):
                if ax == 1 and cols:
                    # stigmator gains are similar on both axes: aim the Y probe at ~1.5 px response
                    gx = skp * float(np.linalg.norm(cols[0]))
                    if gx > 0:
                        h = float(np.clip(1.5 / gx, 0.02, 0.6))
                for tries in range(2):
                    if left() < (2 if ax == 1 else 4):
                        break
                    s = s0.copy()
                    hi = scope.lim('stigX' if ax == 0 else 'stigY')[1]
                    s[ax] += h if (hi is None or s0[ax] + h <= hi) else -h
                    hh = s[ax] - s0[ax]
                    ma = measure(fb - dp, s, mag_p, f'probe{"XY"[ax]}-')
                    mb = measure(fb + dp, None, None, f'probe{"XY"[ax]}+')
                    pe = pair_eval(ma, mb, kap)
                    if pe is None:
                        log(f'  ff probe stig{"XY"[ax]} at {mag_p:.0f}x: no blur measurement')
                        if mag_p != mag_c:
                            mag_p = mag_c                # no signal at the final mag: probe at the coarse mag
                            skp = alpha / pix_at(mag_p)
                            dp = target_blur_px / skp
                            continue
                        if tries == 0 and left() >= 2 + (2 if ax == 0 else 0):
                            h /= 3.0                     # probe blurred the field out: smaller probe
                            continue
                        break
                    col = (pe['a'] - a0) / hh
                    resp = skp * np.linalg.norm(col) * abs(hh)
                    noise = skp * (pe['sa'] + a0_sd)
                    log(f'  ff probe stig{"XY"[ax]} {hh:+.3f} at {mag_p:.0f}x: astig {skp * np.linalg.norm(pe["a"]):.2f} '
                        f'px (+-{skp * pe["sa"]:.2f}, {pe["n"]} bins), response {resp:.2f} px, x {pe["x"] * 1e6:+.1f} um')
                    fests.append((pe['fc'] - pe['x'], pe['sx'] ** 2 + 1e-24))
                    if resp < max(3 * noise, 0.15) and tries == 0 and left() >= (4 + 2 if ax == 0 else 2 + 2):
                        h *= 3.0
                        continue
                    cols.append(col)
                    sig.append(resp >= max(2 * noise, 0.1))
                    break
            fb = fuse()
            if len(cols) == 2 and not all(sig):
                log('  ff stig probe response below noise: stig unchanged (no blind correction)')
            elif len(cols) == 2:
                G = np.column_stack(cols)
                if abs(np.linalg.det(G)) > 0.05 * float(np.max(np.linalg.norm(G, axis=0))) ** 2:
                    ds = -np.linalg.solve(G, a0)
                    nd = float(np.linalg.norm(ds))
                    if nd > max_stig_step:
                        ds *= max_stig_step / nd
                    s_best = s0 + ds
                    log(f'  ff stig map G [um/unit] {np.round(G * 1e6, 1).tolist()}: stig '
                        f'({s0[0]:+.3f}, {s0[1]:+.3f}) -> ({s_best[0]:+.3f}, {s_best[1]:+.3f})')
                else:
                    log('  ff stig map singular: stig unchanged')
                    G = None
        # ---- B. final mag: verification pairs + Newton corrections -------------------------------------------
        skf = alpha / pix_f
        delta = target_blur_px / skf
        n_ver = 0
        mag_v = m_f
        while left() >= 2:
            ma = measure(fb - delta, s_best if has_stig else None, mag_v, 'verify-')
            mb = measure(fb + delta, None, None, 'verify+')
            pe = pair_eval(ma, mb, kap)
            n_ver += 1
            if pe is None:
                log(f'  ff verify at {mag_v:.0f}x: no blur measurement')
                if mag_v != mag_c:
                    mag_v = mag_c                        # verify where the field has signal
                    skv = alpha / pix_at(mag_v)
                    delta = target_blur_px / skv
                    n_ver -= 1
                    continue
                break
            fests.append((pe['fc'] - pe['x'], pe['sx'] ** 2 + 1e-24))
            fb = fuse()
            ra = float(np.linalg.norm(pe['a']))
            pred = skf * ra
            log(f'  ff verify {n_ver} at {ma["mag"]:.0f}x: focus {pe["x"] * 1e6:+.2f} um off '
                f'({skf * abs(pe["x"]):.2f} +- {skf * pe["sx"]:.2f} px), astig {skf * ra:.2f} px '
                f'(+-{skf * pe["sa"]:.2f}) -> focus {fb * 1e3:.5f} mm')
            if G is not None and skf * ra > 0.5 * tol_px and ra > 2.0 * pe['sa']:
                ds = -np.linalg.solve(G, pe['a'])
                nd = float(np.linalg.norm(ds))
                if nd > max_stig_step:
                    ds *= max_stig_step / nd
                s_best = s_best + ds
                pred = None                              # corrected, not verified
            elif skf * ra <= tol_px or G is None:
                break
        if n_ver == 0:
            out['status'] = 'unverified'
        elif pred is not None and pred > tol_px:
            out['status'] = 'residual-astig'
        else:
            out['status'] = 'ok'
    except _Done:
        pass
    finally:
        fin = {'focus': scope.clip('focus', float(fb))}
        if has_stig:
            fin.update(stigX=scope.clip('stigX', float(s_best[0])), stigY=scope.clip('stigY', float(s_best[1])))
        if scope.has('mag'):
            fin['mag'] = scope.clip('mag', m_f)
        fin = {k: v for k, v in fin.items() if abs(cur(k) - v) > 1e-15 * max(1.0, abs(v))}
        if restore and state['raster_on']:
            fin.update({k: orig[k] for k in ('reduced', 'rsize') if k in orig})
        if restore and 'dwell' in orig and abs(cur('dwell') - float(orig['dwell'])) > 1e-15:
            fin['dwell'] = orig['dwell']
        if fin:
            scope.set(**fin)
            n_act[0] += 1
    img = scope.frame()[0] if final_frame else None
    out.update(focus=cur('focus'), stigX=cur('stigX') if has_stig else None, stigY=cur('stigY') if has_stig else None,
               alpha=(math.sqrt(kap) if kap else None), G=(G.tolist() if G is not None else None),
               frames=scope.frames - frames0, actions=n_act[0], img=img, pred_sigma_px=pred,
               curve=[dict(f=m['f'], sx=m['sx'], sy=m['sy'], mag=m['mag'], tag=m['tag']) for m in curve])
    log(f"  fine focus {out['status']}: focus {out['focus'] * 1e3:.5f} mm, stig ({out['stigX']}, {out['stigY']}), "
        f"{out['actions']} actions, {out['frames']} frames")
    return out
