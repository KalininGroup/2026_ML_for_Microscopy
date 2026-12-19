"""Oriented-profile metrology (PLAYBOOK.md section 2 and 7): the 1-D core shared by every periodic challenge.

    line_angle(img)                 angle of straight lines from the 2-D spectrum (0 = lines run up and down)
    sheared_profile(img, phi)       rows shifted by -r*tan(phi) and averaged: the 1-D profile across the lines
    dog_edges(f, sigma)             sub-pixel edge positions (derivative-of-Gaussian extrema) with their sign
    harmonic_period(f, ...)         the longest period whose harmonic family is present (anti-harmonic gain test)
    comb_fit(x, period)             least-squares x = a_type + k * P over all edges, one offset per edge type
    fourier_period(f, p0)           Fourier-series least squares: uses every pixel, no edge detection

Distances are in pixels of the profile; converting to metres is the caller's job (pixel readout).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


def as_float(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64)


def native(img: np.ndarray, res: str) -> np.ndarray:
    """Undo the server's upsampling of reduced scans (512x384 -> each pixel repeated 2x2)."""
    a = as_float(img)
    w = int(res.split("x")[0])
    k = a.shape[1] // w
    if k <= 1:
        return a
    h2, w2 = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h2, :w2].reshape(h2 // k, k, w2 // k, k).mean(axis=(1, 3))


# ---- orientation --------------------------------------------------------------------------------------------------

def line_angle(img: np.ndarray, min_period_px: float = 4.0, max_period_px: float = 400.0) -> tuple[float, float]:
    """(angle, snr) of the dominant straight-line family.

    angle is the tilt of the lines from image vertical in radians (positive = top leans right), taken from the
    strongest peak of the windowed 2-D power spectrum. snr = that peak over the median power at the same radius.
    """
    a = as_float(img)
    a = a - ndimage.gaussian_filter(a, 32)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    fr = np.hypot(fx, fy)
    ok = (fr > 1 / max_period_px) & (fr < 1 / min_period_px) & (fx > 0)
    q = np.where(ok, p, 0.0)
    i = np.unravel_index(int(np.argmax(q)), q.shape)
    kx, ky = float(fx[0, i[1]]), float(fy[i[0], 0])
    r = fr[i]
    ring = ok & (np.abs(fr - r) < 0.1 * r)
    snr = float(q[i] / max(np.median(p[ring]), 1e-30))
    # wave vector (kx, ky) is perpendicular to the lines; lines vertical <=> ky = 0
    return math.atan2(ky, kx), snr


def sheared_profile(img: np.ndarray, phi: float, rows: slice | None = None, reducer=np.mean) -> np.ndarray:
    """Profile across lines tilted by phi: row r is shifted by -(r - r0) * tan(phi) before averaging."""
    a = as_float(img)
    if rows is not None:
        a = a[rows]
    h, w = a.shape
    t = math.tan(phi)
    if abs(t) * h < 0.05:
        return reducer(a, axis=0)
    r0 = (h - 1) / 2
    x = np.arange(w, dtype=np.float64)
    out = np.empty_like(a)
    for r in range(h):
        out[r] = np.interp(x + (r - r0) * t, x, a[r], left=np.nan, right=np.nan)
    prof = np.nanmedian(out, axis=0) if reducer is np.median else np.nanmean(out, axis=0)
    good = np.isfinite(prof)
    if not good.all():
        prof[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), prof[good])
    return prof


def refine_angle(img: np.ndarray, phi0: float, period_px: float, span_deg: float = 1.0,
                 step_deg: float = 0.05) -> float:
    """Shear angle that maximises the variance of the high-passed profile (section 7.3), parabola-refined."""
    a = as_float(img)
    sig = max(3 * period_px, 5.0)
    phis = phi0 + np.deg2rad(np.arange(-span_deg, span_deg + 1e-9, step_deg))
    v = []
    for phi in phis:
        f = sheared_profile(a, float(phi))
        g = f - ndimage.gaussian_filter1d(f, sig)
        v.append(float(np.var(g[int(sig):-int(sig) or None])))
    j = int(np.argmax(v))
    if 0 < j < len(v) - 1:
        y0, y1, y2 = v[j - 1], v[j], v[j + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        return float(phis[j] + off * (phis[1] - phis[0]))
    return float(phis[j])


# ---- edges --------------------------------------------------------------------------------------------------------

@dataclass
class Edges:
    x: np.ndarray  # sub-pixel positions
    sign: np.ndarray  # +1 rising, -1 falling
    amp: np.ndarray  # |derivative| at the extremum
    sigma_px: float  # smoothing used


def dog_edges(f: np.ndarray, sigma: float = 1.5, rel: float = 0.25, min_sep: float = 3.0) -> Edges:
    """Derivative-of-Gaussian extrema with |d| >= rel * (robust max |d|), refined by a 3-point parabola."""
    d = ndimage.gaussian_filter1d(np.asarray(f, np.float64), sigma, order=1)
    ad = np.abs(d)
    thr = rel * float(np.percentile(ad, 99.5))
    xs, ss, aa = [], [], []
    for i in range(1, len(d) - 1):
        if ad[i] >= thr and ad[i] >= ad[i - 1] and ad[i] > ad[i + 1]:
            y0, y1, y2 = ad[i - 1], ad[i], ad[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            x = i + float(np.clip(off, -0.5, 0.5))
            if xs and x - xs[-1] < min_sep:
                if ad[i] > aa[-1]:
                    xs[-1], ss[-1], aa[-1] = x, float(np.sign(d[i])), float(ad[i])
                continue
            xs.append(x)
            ss.append(float(np.sign(d[i])))
            aa.append(float(ad[i]))
    return Edges(np.array(xs), np.array(ss), np.array(aa), sigma)


# ---- period: anti-harmonic gain test (grating strategy section 3 step 3) ---------------------------------------

def _acf(f: np.ndarray) -> np.ndarray:
    g = np.asarray(f, np.float64) - np.mean(f)
    n = len(g)
    spec = np.fft.rfft(g * np.hanning(n), 2 * n)
    r = np.fft.irfft(np.abs(spec) ** 2)[:n]
    return r / max(r[0], 1e-30)


def _acf_peak(r: np.ndarray, lag: float, frac: float = 0.05) -> float:
    """Lag of the local maximum of r within +-frac of lag, parabola-refined."""
    lo, hi = max(int(lag * (1 - frac)), 1), min(math.ceil(lag * (1 + frac)) + 1, len(r) - 2)
    if hi <= lo:
        return lag
    j = lo + int(np.argmax(r[lo:hi + 1]))
    y0, y1, y2 = r[j - 1], r[j], r[j + 1]
    den = y0 - 2 * y1 + y2
    return j + (0.5 * (y0 - y2) / den if den < 0 else 0.0)


def _r_at(r: np.ndarray, lag: float) -> float:
    return float(np.interp(lag, np.arange(len(r)), r))


@dataclass
class PeriodChoice:
    period: float  # px
    m: int  # chosen candidate index (period = m / f_strongest)
    gains: dict = field(default_factory=dict)
    sigma_gain: float = 0.0
    doubt: list[str] = field(default_factory=list)


def harmonic_period(rows: np.ndarray, min_px: float, max_px: float, max_m: int = 6) -> PeriodChoice | None:
    """Best-repeating supported period from a stack of row profiles (rows x columns, already de-skewed).

    Candidates L_m = m / f_s for the strongest spectral peak f_s. L_m is supported if R(L_m) - R(L_d) > 3 sigma for
    every proper divisor d of m (R = normalised autocorrelation, sigma from 4 interleaved sub-profiles). A true
    period p also repeats at 2p, which the divisor condition rejects because R(2p) - R(p) ~ 0.
    """
    rows = np.asarray(rows, np.float64)
    f = rows.mean(axis=0)
    n = len(f)
    g = (f - np.mean(f)) * np.hanning(n)
    nfft = 1 << math.ceil(math.log2(16 * n))
    pw = np.abs(np.fft.rfft(g, nfft)) ** 2
    fr = np.fft.rfftfreq(nfft)
    ok = (fr >= 1 / max_px) & (fr <= 1 / min_px)
    if not ok.any():
        return None
    fs = float(fr[ok][int(np.argmax(pw[ok]))])
    if fs <= 0:
        return None
    r = _acf(f)
    subs = [_acf(rows[k::4].mean(axis=0)) for k in range(4)] if rows.shape[0] >= 8 else [r]
    cands = {}
    for m in range(1, max_m + 1):
        lag = m / fs
        if lag > min(max_px * 1.05, n / 2.5):
            break
        peak = _acf_peak(r, lag)
        # A refined lag that slid away from m / f_s is a different local maximum, not this harmonic (fake mems
        # seed 6: L_5 slid 5 % and passed the gain test against L_1, giving 2.4 P).
        if abs(peak / lag - 1) <= 0.02:
            cands[m] = peak
        elif m == 1:  # the strongest component itself need not be a repeat (it can be a harmonic): keep its lag
            cands[m] = lag
    if 1 not in cands:
        return None
    supported = [1]
    gains, sig_g = {}, 0.0
    for m, lag in cands.items():
        if m == 1:
            continue
        ok_m = True
        for d in (d for d in range(1, m) if m % d == 0 and d in cands):
            g_main = _r_at(r, lag) - _r_at(r, cands[d])
            g_sub = [_r_at(s, lag) - _r_at(s, cands[d]) for s in subs]
            sg = max(float(np.std(g_sub)) / 2 if len(g_sub) > 1 else 0.0, 0.003)
            gains[(m, d)] = g_main
            sig_g = max(sig_g, sg)
            if g_main <= 3 * sg:
                ok_m = False
        if ok_m:
            supported.append(m)
    # Of the supported lags, a true period repeats best: take the highest R, and among those within 3 sigma of it the
    # shortest (a multiple of the period repeats as well, and the divisor test already removed most of those).
    # "Longest supported" alone picked 5/3 P on fake mems seed 9: L_5 passed the gain test against L_1 but repeats
    # worse than L_3 = P.
    rs = {m: _r_at(r, cands[m]) for m in supported}
    r_top = max(rs.values())
    m_best = min(m for m in supported if rs[m] >= r_top - 3 * max(sig_g, 0.003))
    choice = PeriodChoice(cands[m_best], m_best, {f"{a}/{b}": v for (a, b), v in gains.items()}, sig_g)
    for (m, d), gv in gains.items():
        if 2 * sig_g < gv < 4 * sig_g:
            choice.doubt.append(f"marginal gain {m}/{d}")
    return choice


# ---- comb fit -----------------------------------------------------------------------------------------------------

@dataclass
class CombFit:
    period: float  # px
    se: float  # px, inflated by sqrt(chi2/dof)
    n_edges: int
    n_types: int
    rms: float  # px
    per_type: list[float]  # period from each edge type alone
    residuals: np.ndarray
    k: np.ndarray
    types: np.ndarray


def _phase_types(x: np.ndarray, sign: np.ndarray, p: float, max_types: int) -> np.ndarray:
    """Cluster edges into types by (sign, phase mod p): gaps in the sorted circular phase split the clusters."""
    types = np.full(len(x), -1, int)
    t0 = 0
    for s in (-1.0, 1.0):
        idx = np.flatnonzero(sign == s)
        if len(idx) == 0:
            continue
        ph = np.mod(x[idx] - x.min(), p) / p
        order = np.argsort(ph)
        sp = ph[order]
        gaps = np.diff(np.concatenate([sp, sp[:1] + 1.0]))
        # cut at the largest gaps; at most max_types/2 clusters per sign, and only gaps > 0.12 of a period
        cut_n = max(1, max_types // 2)
        big = [i for i in np.argsort(gaps)[::-1][:cut_n] if gaps[i] > 0.12]
        if not big:
            big = [int(np.argmax(gaps))]
        big = sorted(big)
        lab = np.zeros(len(sp), int)
        for j, b in enumerate(big):
            lab[(np.arange(len(sp)) > b)] = j + 1
        lab[np.arange(len(sp)) > big[-1]] = 0  # wrap-around segment joins the first cluster
        types[idx[order]] = t0 + lab
        t0 += len(big)
    return types


def comb_fit(x: np.ndarray, sign: np.ndarray, p0: float, max_types: int = 4, reject: float = 0.1,
             iters: int = 3) -> CombFit | None:
    """x_i = a_type(i) + k_i * P by least squares, one free offset per edge type and one common slope."""
    x = np.asarray(x, np.float64)
    sign = np.asarray(sign, np.float64)
    if len(x) < 4:
        return None
    p = float(p0)
    keep = np.ones(len(x), bool)
    fit = None
    for _ in range(iters):
        types = _phase_types(x, sign, p, max_types)
        nt = int(types.max()) + 1
        k = np.zeros(len(x))
        for t in range(nt):
            m = types == t
            if m.any():
                base = np.min(x[m])
                k[m] = np.round((x[m] - base) / p)
        # design: [k, onehot(types)]
        sel = keep & (types >= 0)
        if sel.sum() < nt + 2:
            return None
        A = np.zeros((sel.sum(), 1 + nt))
        A[:, 0] = k[sel]
        A[np.arange(sel.sum()), 1 + types[sel]] = 1.0
        coef, *_ = np.linalg.lstsq(A, x[sel], rcond=None)
        res_all = x - (coef[0] * k + coef[1 + np.clip(types, 0, nt - 1)])
        p = float(coef[0])
        new_keep = np.abs(res_all) <= reject * p
        dof = max(sel.sum() - (1 + nt), 1)
        chi = float(np.sum(res_all[sel] ** 2) / dof)
        try:
            cov = np.linalg.inv(A.T @ A) * chi
            se = float(math.sqrt(max(cov[0, 0], 0.0)))
        except np.linalg.LinAlgError:
            se = float("nan")
        per = []
        for t in range(nt):
            m = sel & (types == t)
            if m.sum() >= 3 and np.ptp(k[m]) > 0:
                per.append(float(np.polyfit(k[m], x[m], 1)[0]))
        fit = CombFit(p, se, int(sel.sum()), nt, float(math.sqrt(chi)), per, res_all, k, types)
        if (new_keep == keep).all():
            break
        keep = new_keep
    return fit


# ---- Fourier-series least squares --------------------------------------------------------------------------------

def fourier_period(f: np.ndarray, p0: float, n_harm: int = 6, span: float = 0.03) -> float:
    """Period minimising the residual of a quadratic background plus n_harm harmonics (golden-section search)."""
    y = np.asarray(f, np.float64)
    x = np.arange(len(y), dtype=np.float64)
    xc = (x - x.mean()) / len(x)
    base = [np.ones_like(x), xc, xc * xc]

    def cost(p: float) -> float:
        cols = list(base)
        for n in range(1, n_harm + 1):
            if n / p >= 0.5:
                break
            w = 2 * math.pi * n * x / p
            cols += [np.cos(w), np.sin(w)]
        A = np.stack(cols, axis=1)
        _, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(res[0]) if len(res) else float(np.sum((A @ np.linalg.lstsq(A, y, rcond=None)[0] - y) ** 2))

    a, b = p0 * (1 - span), p0 * (1 + span)
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = cost(c), cost(d)
    while b - a > 1e-7 * p0:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = cost(d)
    return (a + b) / 2


def harmonic_powers(img: np.ndarray, period_px: float, angle: float, n_max: int = 3) -> list[tuple[float, float]]:
    """[(power, snr)] of harmonics 1..n_max of a line pattern, from the 2-D spectrum (focus metric, grating 3.0)."""
    a = as_float(img)
    a = a - ndimage.gaussian_filter(a, 32)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fft2(a * win)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    # project onto the wave vector direction
    c, s = math.cos(angle), math.sin(angle)
    fpar = fx * c + fy * s
    fperp = -fx * s + fy * c
    out = []
    f1 = 1.0 / period_px
    for n in range(1, n_max + 1):
        if n * f1 >= 0.5:
            out.append((0.0, 0.0))
            continue
        band = (np.abs(np.abs(fpar) - n * f1) < 0.08 * n * f1) & (np.abs(fperp) < 0.02)
        side = ((np.abs(np.abs(fpar) - n * f1) >= 0.08 * n * f1) & (np.abs(np.abs(fpar) - n * f1) < 0.24 * n * f1)
                & (np.abs(fperp) < 0.02))
        pb = float(p[band].sum())
        bg = float(p[side].mean() * band.sum()) if side.any() else 0.0
        out.append((max(pb - bg, 0.0), pb / max(bg, 1e-30)))
    return out
