"""Reference-free error estimate of one AFM scan: trace/retrace pair plus (optional) error channels.

`analyse` turns the four images of one scan into the numbers the quality score uses (`score.quality_score`), `truth`
computes the true error of a simulated scan against its noise-free contact image. Nothing here is fitted to a data
set and nothing needs a reference image. The other candidates that were compared before this choice, and the
baselines from the literature, are in `candidates`.

Data model (all arrays (ny, nx) in nm, stored by position: row = line, column = fast-axis pixel)
    T, R        height trace / retrace          E_T, E_R    error trace / retrace (deflection - setpoint)
    T + E_T = h + n   (contact height h = surface dilated by the tip, plus distance disturbance and sensor
    noise), so U = T + E is the "tracking-corrected" image. The loop lags: T is h filtered causally in +x,
    R in -x. First-order loop with lag length delta (px), k in rad/px:
        T^ = h^ / (1 + i k delta),  R^ = h^ / (1 - i k delta),  E_T^ = h^ i k delta / (1 + i k delta)
    The tracking error is direction-odd; arg(T^ conj(R^)) = -2 atan(k delta), about -2 k delta at small k.

Fixed preprocessing (part of the metric)
    Crop `edge_px` columns on both sides of every channel; fit one least-squares plane to M = (T + R) / 2
    and subtract it from T and R (not from the errors). No per-line levelling: the line means are the k = 0
    part and get their own estimators.

Fast-axis spectra (k > 0), per line: remove the line mean, Hann window, rfft; one-sided power normalised
so that the sum over k > 0 is the mean variance per pixel (window power compensated). Averages over the
L lines: P_T, P_R, C_TR = <T^ conj(R^)>, the same for the errors (C_E) and for U (C_U). The magnitude of an
averaged cross-spectrum needs no registration but is biased upward by about sqrt(P_a P_b / L) where
nothing is coherent: |C|_d = sqrt(max(|C|^2 - (P_a P_b - |C|^2) / (L - 1), 0)). (This is the unbiased
coherence estimate (L g^2 - 1) / (L - 1). Subtracting P_a P_b / L instead would leave a noise floor of
P / (2 L) under a fully coherent signal, i.e. cap the measurable signal-to-noise ratio at 2 L.)
    S_rep  = |C_TR|_d                    power both passes share (repeatable)
    N      = max((P_T + P_R)/2 - S_rep, 0)   pass-independent noise power in one height image
    Trk    = |C_E|_d                     tracking-error power of one pass (error-channel noise drops out)
    S_true = |C_U|_d                     power of the true contact surface
    pair_shift_px: weighted linear fit of arg(C_TR) = -k s over bins with coherence > 0.5 (the lateral
                   shift that registers the pair; positive = trace displaced towards +x, as a lag does)
    lag_px:        weighted fit of arg(C_TR) = -2 atan(k delta) over the same bins (first-order loop).
                   |pair_shift_px| / 2 is the small-k limit of the same number and reads low once
                   k delta is not small
    Trk_h  = S_rep (k lag_px)^2,  S_true_h = S_rep (1 + (k lag_px)^2)      height-only estimates
    eps = (Trk + N) / S_true    error-to-signal ratio of one pass against the true contact surface
    eps_h = (Trk_h + N) / S_true_h              the same from the heights alone
Both weights of the two fits are S_rep (coherent power), so the fits describe the wavelengths that carry
the image; the phase is unwrapped against the integer cross-correlation peak.

Line means (k = 0, slow axis), m_T(y), m_R(y) after the plane removal
    line_common_rms_nm      sqrt(cov_y(m_T, m_R) - V_s): line offsets both passes share. V_s is the variance an
                            isotropic surface gives to the mean of the n pixels of a line: V_s = (two-sided power
                            per bin at k -> 0) = half the mean of bins 2..5 of the surface spectrum (S_true, or
                            S_rep without error channels; bin 1 is lowered by the mean removal). Assumes a spectrum
                            that is flat below k = 5 / n; longer structure is counted as line noise.
    line_indep              sqrt(var_y(m_T - m_R) / 2): pass-independent line offsets, added to the noise

Numbers of `analyse`
    noise_rms_nm = sqrt(sum N + line_indep^2), tracking_rms_nm = sqrt(sum Trk), signal_rms_nm = sqrt(sum S_true)
    err_est_nolines_nm = sqrt(noise^2 + tracking^2): estimated RMS error of one pass inside the lines, i.e. after
    line levelling; it does not see line offsets (line_common_rms_nm) or smoothing after the scan (raw_ratio).
    `_h` = the same from the heights alone (identical whether or not error channels are passed).
    lambda_nm: smallest trustworthy wavelength. eps is summed in 16 log-spaced k bands (sum of error
    power over sum of signal power per band); lambda is where the band ratio first reaches 0.5 going up
    in k (crossing interpolated in log k), 2 * pixel if it never does, the scan width if the lowest band
    already does. lambda_h_nm: the same on eps_h.
    raw_ratio: flag for heights that were filtered after the scan. An integral
    controller moves z with Ki * error, so k^2 P_height / P_error is the same at every k, whatever the
    sample, the gain, the speed and the sensor noise. raw_ratio = that quantity in the top quarter of k
    over its value at 0.02..0.1 cycles/px (geometric means, both passes): about 1 for raw data, larger
    with readout noise on the height, far below 1 after smoothing the heights. Needs the recorded
    error channels. Derived for Kp = 0; with Kp up to 0.2 raw data still gave 0.9 to 2.1 in the simulator.

What the estimators cannot see (by construction): anything both passes share at k > 0 with a stable phase
counts as surface. That is the tip (accepted: the tip has its own score), scanner bow, and a vibration
whose period divides twice the line period (its phase then repeats in every line). Common line offsets
are caught only through the k = 0 part.

Needs numpy; the self-check also needs scipy and `copilot.sim.afm_sim` (numba).
Self-check, from the repo root: `conda run -n microhack python -m copilot.quality.metrics`.
"""
from __future__ import annotations

import math
import sys

import numpy as np

__all__ = ["KEYS", "analyse", "truth"]

KEYS = ("err_est_nolines_nm", "noise_rms_nm", "tracking_rms_nm", "signal_rms_nm", "lambda_nm",
        "tracking_h_rms_nm", "signal_h_rms_nm", "lambda_h_nm", "lag_px", "line_common_rms_nm", "raw_ratio")

_N_BANDS = 16                 # log-spaced k bands of the wavelength rule
_COH_MIN = 0.5                # coherence a bin needs to enter the lag fits
_MIN_PX = 16                  # fewest columns left after the crop


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------
def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a)))) if np.size(a) else math.nan


def _images(arrays, edge_px: int, pixel_size_nm: float) -> list:
    """Check shapes, crop `edge_px` columns on both sides. None stays None."""
    if not (pixel_size_nm > 0 and math.isfinite(pixel_size_nm)):
        raise ValueError("pixel_size_nm must be positive")
    if edge_px < 0:
        raise ValueError("edge_px must be >= 0")
    out, shape = [], None
    for a in arrays:
        if a is None:
            out.append(None)
            continue
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError("images must be 2D (ny, nx)")
        if shape is None:
            shape = a.shape
        elif a.shape != shape:
            raise ValueError(f"image shapes differ: {a.shape} vs {shape}")
        out.append(a[:, edge_px:a.shape[1] - edge_px])
    if shape[1] - 2 * edge_px < _MIN_PX:
        raise ValueError(f"fewer than {_MIN_PX} columns left after cropping {edge_px} px on both sides")
    return out


def _plane(a: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares plane of an image: (plane, slope per pixel along x, slope per line along y)."""
    ny, nx = a.shape
    x = np.arange(nx) - 0.5 * (nx - 1)
    y = np.arange(ny) - 0.5 * (ny - 1)
    sx = float(a.mean(axis=0) @ x / (x @ x))
    sy = float(a.mean(axis=1) @ y / (y @ y)) if ny > 1 else 0.0
    return a.mean() + sx * x[None, :] + sy * y[:, None], sx, sy


def _hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)


def _line_fft(a: np.ndarray, win: np.ndarray) -> np.ndarray:
    """Windowed rfft of every line (mean removed), bins k > 0, scaled so that mean_lines |.|^2 is the
    one-sided power per bin and its sum over the bins is the variance per pixel."""
    n = a.shape[1]
    f = np.fft.rfft((a - a.mean(axis=1, keepdims=True)) * win, axis=1)[:, 1:]
    scale = np.full(f.shape[1], 2.0 / (n * float(win @ win)))
    if n % 2 == 0:
        scale[-1] *= 0.5                                  # the Nyquist bin has no mirror bin
    return f * np.sqrt(scale)


def _power(f: np.ndarray) -> np.ndarray:
    return (f.real ** 2 + f.imag ** 2).mean(axis=0)


def _cross(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    return (fa * fb.conj()).mean(axis=0)


def _debiased(c: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_lines: int) -> np.ndarray:
    """|C| of a cross-spectrum averaged over n_lines, without the floor two incoherent channels leave:
    |C|^2 - (P_a P_b - |C|^2) / (L - 1), i.e. the unbiased coherence estimate (L g^2 - 1) / (L - 1)."""
    if n_lines < 2:
        return np.zeros(c.shape)
    c2 = c.real ** 2 + c.imag ** 2
    return np.sqrt(np.maximum(c2 - (pa * pb - c2) / (n_lines - 1), 0.0))


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den; inf where only den is 0, NaN where both are."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.where(num > 0, np.inf, np.nan))


def _pair_lag(k_rad: np.ndarray, c: np.ndarray, coherence: np.ndarray, weight: np.ndarray, n: int):
    """Lateral shift s (linear phase -k s) and first-order lag delta (phase -2 atan(k delta)) of a pair
    from its cross-spectrum; both signed, positive = first channel displaced towards +x. Third value: the
    weighted squared phase residual of the first-order fit over that of the linear fit. All NaN if fewer
    than three bins are coherent."""
    sel = (coherence > _COH_MIN) & (weight > 0)
    if sel.sum() < 3:
        return math.nan, math.nan, math.nan
    xc = np.fft.irfft(np.concatenate([[0.0], np.where(sel, c, 0.0)]), n)     # cross-correlation, peak at s
    lags = np.fft.fftfreq(n, 1.0 / n)
    near = np.abs(lags) <= n // 4
    s = float(lags[near][np.argmax(xc[near])])
    k, cs, w = k_rad[sel], c[sel], weight[sel]
    for _ in range(3):                                    # linear model: exact after the first unwrap
        r = np.angle(cs * np.exp(1j * k * s))
        s -= float((w * k * r).sum() / (w * k * k).sum())
    cost_lin = float((w * np.angle(cs * np.exp(1j * k * s)) ** 2).sum())

    def cost(d_: float) -> float:
        return float((w * np.angle(cs * np.exp(2j * np.arctan(k * d_))) ** 2).sum())

    d = 0.5 * s
    for _ in range(30):                                   # Gauss-Newton on the first-order model
        r = np.angle(cs * np.exp(2j * np.arctan(k * d)))
        jac = 2 * k / (1 + (k * d) ** 2)
        curv = float((w * jac * jac).sum())
        if not curv > 1e-12 * float((w * k * k).sum()):   # ran off to a huge lag, where the phase is flat
            d = math.nan
            break
        step = float((w * jac * r).sum()) / curv
        d -= step
        if abs(step) < 1e-6:
            break
    if not (math.isfinite(d) and cost(d) <= cost(0.5 * s)):
        lo, hi = -0.125 * n, 0.125 * n                    # diverged: search the lag on a grid, refined 5 times
        for _ in range(5):
            grid = np.linspace(lo, hi, 101)
            d = float(grid[int(np.argmin([cost(v) for v in grid]))])
            lo, hi = d - (grid[1] - grid[0]), d + (grid[1] - grid[0])
        if cost(0.5 * s) < cost(d):
            d = 0.5 * s                                   # no gain over the small-k limit: keep that
    return s, d, (cost(d) / cost_lin if cost_lin > 0 else math.nan)


def _mean_variance(spec: np.ndarray) -> float:
    """V_s: variance of the mean of the n pixels of a line of a stationary surface with one-sided power
    `spec` (bins k > 0): half the power per bin at k -> 0, taken as the mean of bins 2..5."""
    return 0.5 * float(spec[1:5].mean()) if spec.size >= 5 else 0.0


def _band_starts(nk: int) -> np.ndarray:
    """First bin (0-based) of each of up to `_N_BANDS` log-spaced, non-empty bands over nk bins."""
    edges = np.unique(np.round(np.geomspace(1.0, nk + 1.0, _N_BANDS + 1)).astype(int))
    return edges[:-1] - 1


def _limit_wavelength(num: np.ndarray, den: np.ndarray, threshold: float, n: int, pixel_size_nm: float) -> float:
    """Wavelength (nm) where the band ratio sum(num) / sum(den) first reaches `threshold` going up in k."""
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        return math.nan
    starts = _band_starts(num.size)
    nb, db = np.add.reduceat(num, starts), np.add.reduceat(den, starts)
    if not (nb.sum() > 0 or db.sum() > 0):
        return math.nan
    ratio = _ratio(nb, db)
    logj = np.log(np.arange(1, num.size + 1))
    stops = np.append(starts[1:], num.size)
    centre = np.array([logj[a:b].mean() for a, b in zip(starts, stops)])     # log of the band's bin number
    hit = np.flatnonzero(ratio >= threshold)
    if hit.size == 0:
        return 2.0 * pixel_size_nm
    b = int(hit[0])
    if b == 0:
        return n * pixel_size_nm
    r0, r1 = ratio[b - 1], ratio[b]
    if not (np.isfinite(r0) and np.isfinite(r1)):
        t = 1.0
    elif r0 > 0:
        t = math.log(threshold / r0) / math.log(r1 / r0)
    else:
        t = (threshold - r0) / (r1 - r0)
    return n * pixel_size_nm / math.exp(centre[b - 1] + t * (centre[b] - centre[b - 1]))


# ----------------------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------------------
def _core(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm: float, edge_px: int):
    """(numbers of `analyse`, intermediate results for `candidates`); the second is None for non-finite input."""
    px = float(pixel_size_nm)
    if error_trace is None or error_retrace is None:
        error_trace = error_retrace = None
    T, R, ET, ER = _images((height_trace, height_retrace, error_trace, error_retrace), int(edge_px), px)
    ny, n = T.shape
    sc = {key: math.nan for key in KEYS}
    if not all(np.isfinite(a).all() for a in (T, R, ET, ER) if a is not None):
        return sc, None                                   # non-finite input (e.g. a diverged loop): all NaN

    plane, _, slope_y = _plane(0.5 * (T + R))
    T = T - plane
    R = R - plane
    win = _hann(n)
    jbin = np.arange(1, n // 2 + 1)
    k_rad = 2 * np.pi * jbin / n

    # ---- fast-axis spectra -------------------------------------------------------------------------------
    fT, fR = _line_fft(T, win), _line_fft(R, win)
    P_T, P_R, C_TR = _power(fT), _power(fR), _cross(fT, fR)
    S_rep = _debiased(C_TR, P_T, P_R, ny)
    N = np.maximum(0.5 * (P_T + P_R) - S_rep, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        coh = np.where(P_T * P_R > 0, np.abs(C_TR) / np.sqrt(P_T * P_R), 0.0)
    shift, lag, fit_ratio = _pair_lag(k_rad, C_TR, coh, S_rep, n)
    lag_abs = abs(lag) if lag == lag else 0.0             # nothing coherent: nothing to mistrack
    Trk_h = S_rep * (k_rad * lag_abs) ** 2
    S_true_h = S_rep + Trk_h
    Trk = S_true = None
    if ET is not None:
        fET, fER = _line_fft(ET, win), _line_fft(ER, win)
        Trk = _debiased(_cross(fET, fER), _power(fET), _power(fER), ny)
        fUT, fUR = fT + fET, fR + fER                     # U = T + E (the transform is linear)
        S_true = _debiased(_cross(fUT, fUR), _power(fUT), _power(fUR), ny)
        p_err = _power(fET) + _power(fER)
        low, top_k = (jbin >= 0.02 * n) & (jbin <= 0.1 * n), jbin >= 0.375 * n
        if low.any() and (p_err > 0).all() and (P_T + P_R > 0).all():
            transfer = np.log(k_rad ** 2 * (P_T + P_R) / p_err)
            sc["raw_ratio"] = math.exp(float(transfer[top_k].mean() - transfer[low].mean()))

    # ---- line means (k = 0) ------------------------------------------------------------------------------
    mT, mR = T.mean(axis=1), R.mean(axis=1)
    v_common = line_indep = 0.0
    if ny >= 3:
        line_indep = math.sqrt(float(np.var(mT - mR)) / 2)
        v_common = float(np.mean((mT - mT.mean()) * (mR - mR.mean())))
        sc["line_common_rms_nm"] = math.sqrt(max(v_common - _mean_variance(S_rep if S_true is None else S_true), 0.0))

    # ---- error estimates ---------------------------------------------------------------------------------
    noise2 = float(N.sum()) + line_indep ** 2
    sc.update(noise_rms_nm=math.sqrt(noise2), tracking_h_rms_nm=math.sqrt(float(Trk_h.sum())),
              signal_h_rms_nm=math.sqrt(float(S_true_h.sum())), lag_px=abs(lag),
              lambda_h_nm=_limit_wavelength(Trk_h + N, S_true_h, 0.5, n, px))
    if ET is not None:
        trk2 = float(Trk.sum())
        sc.update(tracking_rms_nm=math.sqrt(trk2), signal_rms_nm=math.sqrt(float(S_true.sum())),
                  err_est_nolines_nm=math.sqrt(noise2 + trk2), lambda_nm=_limit_wavelength(Trk + N, S_true, 0.5, n, px))
    return sc, dict(T=T, R=R, ET=ET, ER=ER, slope_y=slope_y, jbin=jbin, k_rad=k_rad, P_T=P_T, P_R=P_R, C_TR=C_TR,
                    S_rep=S_rep, N=N, coh=coh, shift=shift, fit_ratio=fit_ratio, Trk_h=Trk_h, S_true_h=S_true_h, Trk=Trk,
                    S_true=S_true, mT=mT, mR=mR, v_common=v_common, line_indep=line_indep, noise2=noise2)


def analyse(height_trace, height_retrace, error_trace=None, error_retrace=None, *, pixel_size_nm: float,
            edge_px: int = 8) -> dict[str, float]:
    """The numbers in KEYS for one scan, as floats (see the module docstring).

    Images are (ny, nx) in nm, stored by position. Without both error channels the error-based entries
    (tracking_rms_nm, signal_rms_nm, err_est_nolines_nm, lambda_nm, raw_ratio) are NaN. An entry that
    cannot be computed is NaN; non-finite input gives all NaN. Shape errors raise ValueError.
    """
    return _core(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm, edge_px)[0]


def truth(height_trace, height_retrace, ideal, surface=None, *, pixel_size_nm: float,
          edge_px: int = 8) -> dict[str, float]:
    """True error of a simulated scan against `ideal` (noise-free contact image, nm, same grid) and, if
    given, against `surface` (before tip dilation). Same crop as `analyse`. All error values are quadratic
    means over the two passes X = trace, retrace of rms(X - reference):
        true_err_<ref>_plane_nm   least-squares plane removed from the difference (main target)
        true_err_<ref>_lines_nm   every line's mean removed (what is left after ordinary line levelling)
        true_err_<ref>_raw_nm     only the global mean removed
    with <ref> = ideal, surface (NaN without `surface`). Also true_signal_rms_nm (rms of `ideal` after
    plane removal), true_snr = true_signal^2 / true_err_ideal_plane^2 and true_lambda_nm: the wavelength
    rule of `analyse` on eps_true(k) = <|X^ - I^|^2> / <|I^|^2>, threshold 0.5 (difference after plane
    removal; line means removed, Hann window)."""
    px = float(pixel_size_nm)
    T, R, I, S = _images((height_trace, height_retrace, ideal, surface), int(edge_px), px)
    n = T.shape[1]
    out = {f"true_err_{ref}_{kind}_nm": math.nan for ref in ("ideal", "surface") for kind in ("plane", "lines", "raw")}
    out.update(true_signal_rms_nm=math.nan, true_snr=math.nan, true_lambda_nm=math.nan)
    if not all(np.isfinite(a).all() for a in (T, R, I)):
        return out
    win = _hann(n)
    for ref, name in ((I, "ideal"), (S, "surface")):
        if ref is None or not np.isfinite(ref).all():
            continue
        acc = {"plane": 0.0, "lines": 0.0, "raw": 0.0}
        err_spec = 0.0
        for X in (T, R):
            d = X - ref
            dp = d - _plane(d)[0]
            acc["plane"] += float(np.mean(dp ** 2)) / 2
            acc["lines"] += float(np.mean((d - d.mean(axis=1, keepdims=True)) ** 2)) / 2
            acc["raw"] += float(np.var(d)) / 2
            if name == "ideal":
                err_spec = err_spec + _power(_line_fft(dp, win)) / 2
        for kind, v in acc.items():
            out[f"true_err_{name}_{kind}_nm"] = math.sqrt(v)
        if name == "ideal":
            flat = I - _plane(I)[0]
            out["true_signal_rms_nm"] = _rms(flat)
            if acc["plane"] > 0:
                out["true_snr"] = out["true_signal_rms_nm"] ** 2 / acc["plane"]
            out["true_lambda_nm"] = _limit_wavelength(err_spec, _power(_line_fft(flat, win)), 0.5, n, px)
    return out


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _rough_field(shape, sq_nm: float, corr_px: float, seed: int) -> np.ndarray:
    """Isotropic, periodic Gaussian rough field: white noise filtered in Fourier space so that the
    autocovariance is sq^2 exp(-r^2 / corr^2) (corr = 1/e correlation length), std exactly sq_nm."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    ky = 2 * np.pi * np.fft.fftfreq(shape[0])[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(shape[1])[None, :]
    f = np.fft.rfft2(rng.standard_normal(shape)) * np.exp(-(kx ** 2 + ky ** 2) * corr_px ** 2 / 8)
    h = np.fft.irfft2(f, s=shape)
    return (h - h.mean()) * (sq_nm / h.std())


def _lagged(h: np.ndarray, delta_px: float, direction: int) -> np.ndarray:
    """h through a causal first-order lag of length delta_px along +x (direction +1) or -x (-1), applied
    in Fourier space as 1 / (1 + i k delta): the exponential filter exp(-x / delta) / delta of a periodic
    row, so there is no start-up transient."""
    k = 2 * np.pi * np.fft.rfftfreq(h.shape[1])
    return np.fft.irfft(np.fft.rfft(h, axis=1) / (1 + direction * 1j * k * delta_px), h.shape[1], axis=1)


def _self_check() -> int:
    from copilot.sim.afm_sim import LoopParams, NoiseParams, scan_image

    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    def within(value: float, target: float, tol: float) -> bool:
        return abs(value / target - 1) < tol

    px, sq, sigma, shape = 2.0, 0.2, 0.07, (500, 500)
    h = _rough_field(shape, sq, 3.5, seed=1)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(2)))
    nT, nR = sigma * rng.standard_normal(shape), sigma * rng.standard_normal(shape)
    zero = np.zeros(shape)

    a = analyse(h + nT, h + nR, zero, zero, pixel_size_nm=px)
    ah = analyse(h + nT, h + nR, pixel_size_nm=px)
    bad = analyse(np.full(shape, np.nan), h, pixel_size_nm=px)
    report("interface", set(a) == set(KEYS) == set(bad) and all(isinstance(v, float) for v in a.values())
           and all(math.isnan(v) for v in bad.values()) and math.isnan(ah["err_est_nolines_nm"])
           and all(ah[k] == a[k] for k in ("noise_rms_nm", "tracking_h_rms_nm", "signal_h_rms_nm", "lag_px", "lambda_h_nm")),
           f"{len(a)} numbers; NaN input gives all NaN; heights alone leave the error-based ones NaN, the others equal")
    report("noise", within(a["noise_rms_nm"], sigma, 0.05) and within(a["signal_rms_nm"], sq, 0.05)
           and a["tracking_rms_nm"] < 0.1 * sigma,
           f"noise {a['noise_rms_nm']:.4f} nm (true {sigma}), signal {a['signal_rms_nm']:.4f} nm (true {sq})")

    T, R = _lagged(h, 2.0, +1), _lagged(h, 2.0, -1)
    a, t = analyse(T, R, h - T, h - R, pixel_size_nm=px), truth(T, R, h, pixel_size_nm=px)
    report("lag", within(a["lag_px"], 2.0, 0.10) and within(a["tracking_rms_nm"], t["true_err_ideal_lines_nm"], 0.10)
           and within(a["tracking_h_rms_nm"], t["true_err_ideal_lines_nm"], 0.25),
           f"lag {a['lag_px']:.3f} px (true 2); tracking error {a['tracking_rms_nm']:.4f} nm, heights alone "
           f"{a['tracking_h_rms_nm']:.4f} nm (true {t['true_err_ideal_lines_nm']:.4f})")

    off = 0.3 * rng.standard_normal((shape[0], 1))
    a = analyse(h + nT + off, h + nR + off, zero, zero, pixel_size_nm=px)
    report("line offsets", within(a["line_common_rms_nm"], 0.3, 0.10) and within(a["err_est_nolines_nm"], sigma, 0.05),
           f"line_common {a['line_common_rms_nm']:.4f} nm (true 0.3); error inside the lines {a['err_est_nolines_nm']:.4f} "
           f"nm (true {sigma})")

    est = {}
    for Ki in (500.0, 8000.0):
        s = scan_image(h, pixel_size_nm=px, line_rate_hz=2.0, loop=LoopParams(Ki=Ki), noise=NoiseParams(), scan_seed=7)
        a = analyse(s["height_trace"], s["height_retrace"], s["error_trace"], s["error_retrace"], pixel_size_nm=px)
        t = truth(s["height_trace"], s["height_retrace"], h, pixel_size_nm=px)["true_err_ideal_lines_nm"]
        est[Ki] = a["err_est_nolines_nm"]
        report(f"afm_sim Ki {Ki:.0f}", within(est[Ki], t, 0.25) and a["raw_ratio"] > 0.5,
               f"error inside the lines {est[Ki]:.4f} nm (true {t:.4f}), raw_ratio {a['raw_ratio']:.2f}")
    report("gain", est[500.0] > est[8000.0], "the slower loop has the larger error")
    if fails:
        print(f"FAILED: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
