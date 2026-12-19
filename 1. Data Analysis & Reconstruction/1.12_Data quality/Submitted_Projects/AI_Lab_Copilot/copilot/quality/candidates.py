"""Appendix to `metrics`: every quality candidate that was compared before the score was chosen.

Not used by the score. `bench` ranks these candidates against the true error of simulated scans; the winner,
`err_est_nolines_nm`, and the numbers shown beside it are the ones `metrics.analyse` returns. `analyse` here returns
those plus all other candidates, `spectra` the quantities per fast-axis spatial frequency. `CANDIDATES` gives
the direction of each candidate. Model, preprocessing and spectra: see `metrics`.

More spectra and pair quantities
    eps_pair = N / S_rep      classical pair SSNR^-1 (FRC = 0.5 at eps_pair = 1);  eps_h: height-only
    lag_lin_px                |pair_shift_px| / 2, the small-k limit of lag_px
    lag_fit_ratio             squared phase residual of the first-order fit over that of the linear fit: below 1 the
                              phase bends like a loop lag, above 1 it is straight like a pure lateral offset
                              (scanner, timing)

More line-mean quantities, m_T(y), m_R(y) after the plane removal
    line_common_raw_rms_nm  sqrt(cov_y(m_T, m_R)): everything the two passes share line by line
    line_jump_rms_nm        sqrt(<d_T d_R> / 2), d = first difference of the line means along y: white
                            per-line offsets of std s give s; smooth surface relief gives little
    stripe_peak_ratio, stripe_period_lines: Hann periodogram of the detrended mean line offset, largest
                            bin over the median bin and its period
    drift_nm_per_line       slow-axis slope of the fitted plane (sample tilt and drift, not separable)

More scalars
    err_est_nm = sqrt(noise^2 + tracking^2 + line_common^2), the error of one pass with only the plane removed.
    `_h` = without error channels, `_nolines` without the common line term, `_jump` with line_jump instead of
    line_common. snr_est = signal^2 / err_est^2. lambda_pair_nm: wavelength rule on eps_pair with threshold 1.
    bits_per_um = sum_k log2(1 + S_true / (Trk + N)) dk (k in cycles/um, ratio capped at 1e6).
    Baselines: pair (pair_noise_rms_nm, snr_pair, pair_diff_rms_nm, pair_corr, pair_corr_shifted,
    liu_mismatch), error channel (error_rms_nm), single image on T only (acf_nugget_rms_nm,
    immerkaer_slow_nm, psd_floor_rms_nm), sq_nm.

Self-check, from the repo root: `conda run -n microhack python -m copilot.quality.candidates`.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from copilot.quality.metrics import (_core, _hann, _lagged, _limit_wavelength, _mean_variance, _plane, _ratio, _rms,
                                     _rough_field, truth)

__all__ = ["analyse", "spectra", "truth", "CANDIDATES"]

_RATIO_CAP = 1e6              # cap of the per-bin signal-to-error ratio in bits_per_um
_SHIFT_RANGE = 5              # pair_corr_shifted searches integer shifts within +- this many px

# quality candidates of `analyse`: +1 = larger means a worse image, -1 = larger means a better image
CANDIDATES: dict[str, int] = {
    "err_est_nm": +1, "err_est_h_nm": +1, "err_est_nolines_nm": +1, "err_est_jump_nm": +1,
    "noise_rms_nm": +1, "tracking_rms_nm": +1, "tracking_h_rms_nm": +1,
    "snr_est": -1, "snr_est_h": -1, "mostly_noise": +1,
    "lambda_nm": +1, "lambda_pair_nm": +1, "lambda_h_nm": +1,
    "bits_per_um": -1, "bits_pair_per_um": -1,
    "lag_px": +1, "lag_nm": +1,
    "line_indep_rms_nm": +1, "line_common_rms_nm": +1, "line_common_raw_rms_nm": +1, "line_jump_rms_nm": +1,
    "stripe_peak_ratio": +1,
    "pair_noise_rms_nm": +1, "snr_pair": -1, "pair_diff_rms_nm": +1, "pair_corr": -1, "pair_corr_shifted": -1,
    "liu_mismatch": +1,
    "error_rms_nm": +1,
    "acf_nugget_rms_nm": +1, "immerkaer_slow_nm": +1, "psd_floor_rms_nm": +1,
}

# every key of `analyse` (the rest are descriptions of the scan, not quality candidates)
_INFO_KEYS = ("signal_rms_nm", "signal_h_rms_nm", "sq_nm", "pair_shift_px", "lag_lin_px", "lag_fit_ratio",
              "drift_nm_per_line", "stripe_period_lines", "error_gain_fit", "raw_ratio")
_SPECTRA_KEYS = ("k_cyc_per_nm", "wavelength_nm", "P_T", "P_R", "S_rep", "N", "Trk", "S_true", "Trk_h",
                 "S_true_h", "eps", "eps_pair", "eps_h", "coherence", "phase")


def _sqrt_pos(v: float) -> float:
    return math.sqrt(v) if v > 0 else (0.0 if v == v else math.nan)


def _bits_per_um(sig: np.ndarray, err: np.ndarray, n: int, pixel_size_nm: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sig > 0, np.minimum(sig / err, _RATIO_CAP), 0.0)
    return float(np.log2(1.0 + np.nan_to_num(r, nan=_RATIO_CAP)).sum() * 1e3 / (n * pixel_size_nm))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else math.nan


def _all(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm: float, edge_px: int):
    """Everything `analyse` and `spectra` return: (scalars, spectra)."""
    px = float(pixel_size_nm)
    kept, w = _core(height_trace, height_retrace, error_trace, error_retrace, px, edge_px)
    sc = {key: math.nan for key in (*CANDIDATES, *_INFO_KEYS)}
    sc.update(kept)
    n = np.shape(height_trace)[1] - 2 * int(edge_px)
    jbin = np.arange(1, n // 2 + 1)
    sp = {key: np.full(jbin.size, math.nan) for key in _SPECTRA_KEYS}
    sp["k_cyc_per_nm"] = jbin / (n * px)
    sp["wavelength_nm"] = n * px / jbin
    if w is None:
        return sc, sp
    T, R, ET, ER, mT, mR = (w[k] for k in ("T", "R", "ET", "ER", "mT", "mR"))
    P_T, N, S_rep, Trk, S_true, Trk_h, S_true_h = (w[k] for k in ("P_T", "N", "S_rep", "Trk", "S_true", "Trk_h", "S_true_h"))
    ny, nk, shift, noise2 = T.shape[0], jbin.size, w["shift"], w["noise2"]
    have_err = ET is not None
    sp.update({k: w[k] for k in ("P_T", "P_R", "S_rep", "N", "Trk_h", "S_true_h")}, coherence=w["coh"],
              phase=np.angle(w["C_TR"]), eps_pair=_ratio(N, S_rep), eps_h=_ratio(Trk_h + N, S_true_h))
    if have_err:
        sp.update(Trk=Trk, S_true=S_true, eps=_ratio(Trk + N, S_true))

    # ---- line means (k = 0) ------------------------------------------------------------------------------
    v_common, v_jump = w["v_common"], 0.0
    if ny >= 3:
        v_jump = float(np.mean(np.diff(mT) * np.diff(mR))) / 2
        sc.update(line_indep_rms_nm=w["line_indep"], line_common_raw_rms_nm=_sqrt_pos(v_common),
                  line_jump_rms_nm=_sqrt_pos(v_jump))
    common_h2 = max(v_common - _mean_variance(S_rep), 0.0)
    if ny >= 16:
        y = np.arange(ny) - 0.5 * (ny - 1)
        mM = 0.5 * (mT + mR)
        mM = mM - mM.mean() - (mM @ y) / (y @ y) * y
        pg = np.abs(np.fft.rfft(mM * _hann(ny))[1:]) ** 2
        med = float(np.median(pg))
        if med > 0:
            sc["stripe_peak_ratio"] = float(pg.max() / med)
            sc["stripe_period_lines"] = ny / (int(np.argmax(pg)) + 1.0)
    sc["drift_nm_per_line"] = w["slope_y"]

    # ---- error estimates ---------------------------------------------------------------------------------
    pair_noise2, sig_h2 = float(N.sum()), float(S_true_h.sum())
    err_h2 = noise2 + float(Trk_h.sum()) + common_h2
    sc.update(err_est_h_nm=math.sqrt(err_h2), snr_est_h=sig_h2 / err_h2 if err_h2 > 0 else math.nan,
              pair_shift_px=shift, lag_lin_px=0.5 * abs(shift), lag_nm=sc["lag_px"] * px, lag_fit_ratio=w["fit_ratio"],
              lambda_pair_nm=_limit_wavelength(N, S_rep, 1.0, n, px), bits_pair_per_um=_bits_per_um(S_rep, N, n, px),
              pair_noise_rms_nm=math.sqrt(pair_noise2),
              snr_pair=float(S_rep.sum()) / pair_noise2 if pair_noise2 > 0 else math.nan)
    snr = sc["snr_est_h"]
    if have_err:
        trk2, sig2 = float(Trk.sum()), float(S_true.sum())
        err2 = noise2 + trk2 + max(v_common - _mean_variance(S_true), 0.0)
        snr = sig2 / err2 if err2 > 0 else math.nan
        sc.update(err_est_nm=math.sqrt(err2), err_est_jump_nm=math.sqrt(noise2 + trk2 + max(v_jump, 0.0)), snr_est=snr,
                  bits_per_um=_bits_per_um(S_true, Trk + N, n, px),
                  error_rms_nm=math.sqrt(0.5 * (float(np.var(ET)) + float(np.var(ER)))))
        dE = ET - ER
        dE = dE - dE.mean()
        den = float((dE * dE).sum())
        # scale g of the error channel that makes T + g E direction-even: 1 if units and sign are right
        sc["error_gain_fit"] = -float(((T - R) * dE).sum()) / den if den > 0 else math.nan
    if snr == snr:
        sc["mostly_noise"] = 1.0 if snr < 1.0 else 0.0

    # ---- baselines in pixel space ------------------------------------------------------------------------
    Tl, Rl = T - mT[:, None], R - mR[:, None]
    sc["pair_diff_rms_nm"] = _rms(Tl - Rl) / math.sqrt(2)
    sc["pair_corr"] = _pearson(Tl, Rl)
    best = -math.inf
    for s in range(-_SHIFT_RANGE, _SHIFT_RANGE + 1):      # T(x) against R(x - s)
        c = _pearson(Tl[:, max(s, 0):n + min(s, 0)], Rl[:, max(-s, 0):n + min(-s, 0)])
        best = max(best, c) if c == c else best
    sc["pair_corr_shifted"] = best if math.isfinite(best) else math.nan
    M = 0.5 * (T + R)
    span = float(M.max() - M.min())
    sc["liu_mismatch"] = float(np.mean(np.abs(T - R))) / span if span > 0 else math.nan
    sc["sq_nm"] = _rms(0.5 * (Tl + Rl))
    acov = [float(np.mean(Tl[:, :n - lag_] * Tl[:, lag_:])) for lag_ in range(4)]
    sc["acf_nugget_rms_nm"] = _sqrt_pos(acov[0] - (3 * acov[1] - 3 * acov[2] + acov[3]))
    if ny >= 3:
        sc["immerkaer_slow_nm"] = _rms(T[2:] - 2 * T[1:-1] + T[:-2]) / math.sqrt(6)
    top = max(1, int(round(0.1 * nk)))
    sc["psd_floor_rms_nm"] = math.sqrt(float(P_T[-top:].mean()) * nk)
    return sc, sp


def analyse(height_trace, height_retrace, error_trace=None, error_retrace=None, *, pixel_size_nm: float,
            edge_px: int = 8) -> dict[str, float]:
    """Quality candidates of one scan as a flat dict of floats (see the module docstring for each key).

    Images are (ny, nx) in nm, stored by position. Without both error channels the error-based entries
    (tracking_rms_nm, signal_rms_nm, err_est_nm, err_est_nolines_nm, err_est_jump_nm, snr_est, lambda_nm,
    bits_per_um, error_rms_nm, error_gain_fit) are NaN and mostly_noise uses snr_est_h. An entry that
    cannot be computed is NaN; non-finite input gives all NaN. Shape errors raise ValueError.
    """
    return _all(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm, edge_px)[0]


def spectra(height_trace, height_retrace, error_trace=None, error_retrace=None, *, pixel_size_nm: float,
            edge_px: int = 8) -> dict[str, np.ndarray]:
    """The spectral estimators per fast-axis frequency (bins k > 0 of the cropped line, n // 2 values):
    k_cyc_per_nm, wavelength_nm, P_T, P_R, S_rep, N, Trk, S_true, Trk_h, S_true_h, eps, eps_pair, eps_h,
    coherence (|C_TR| / sqrt(P_T P_R), not debiased), phase (arg C_TR, rad). Powers are one-sided, nm^2
    per bin (their sum is a variance). Trk, S_true, eps are NaN without error channels."""
    return _all(height_trace, height_retrace, error_trace, error_retrace, pixel_size_nm, edge_px)[1]


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    import time

    from scipy.ndimage import gaussian_filter1d

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    def within(value: float, target: float, tol: float) -> bool:
        return abs(value / target - 1) < tol

    px, sq, sigma = 2.0, 0.2, 0.07
    shape = (500, 500)
    h = _rough_field(shape, sq, 3.5, seed=1)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(2)))
    nT, nR = sigma * rng.standard_normal(shape), sigma * rng.standard_normal(shape)
    zero = np.zeros(shape)

    # (0) interface and speed -------------------------------------------------------------------------------
    t = time.perf_counter()
    a1 = analyse(h + nT, h + nR, zero, zero, pixel_size_nm=px)
    t_an = time.perf_counter() - t
    a1h = analyse(h + nT, h + nR, pixel_size_nm=px)
    s1 = spectra(h + nT, h + nR, zero, zero, pixel_size_nm=px)
    err_keys = ("tracking_rms_nm", "signal_rms_nm", "err_est_nm", "err_est_nolines_nm", "err_est_jump_nm", "snr_est",
                "lambda_nm", "bits_per_um", "error_rms_nm", "error_gain_fit", "raw_ratio")
    same_h = all(a1[key] == a1h[key] for key in a1 if key not in err_keys)
    bad = analyse(np.full(shape, np.nan), h, pixel_size_nm=px)
    ok = (set(CANDIDATES) <= set(a1) and set(a1) == set(CANDIDATES) | set(_INFO_KEYS) and set(s1) == set(_SPECTRA_KEYS)
          and all(isinstance(v, float) for v in a1.values()) and all(v.shape == (242,) for v in s1.values())
          and all(math.isnan(a1h[key]) for key in err_keys) and same_h and t_an < 1.0
          and all(math.isnan(v) for v in bad.values()) and set(CANDIDATES.values()) <= {1, -1})
    report("0", ok, f"analyse: {len(a1)} float keys ({len(CANDIDATES)} candidates), spectra: {len(s1)} arrays of "
                    f"{s1['P_T'].size} bins; height-only mode: the {len(err_keys)} error-based keys are NaN, all "
                    f"others identical to the run with error channels; NaN input gives all NaN; analyse on "
                    f"500 x 500 takes {1e3 * t_an:.0f} ms")

    # (1) white noise on both passes -------------------------------------------------------------------------
    hc = h[:, 8:-8]
    true_vs = float(np.var((hc - _plane(hc)[0]).mean(axis=1)))
    ok = (within(a1["noise_rms_nm"], sigma, 0.05) and within(a1["signal_rms_nm"], sq, 0.05)
          and a1["tracking_rms_nm"] < 0.1 * sigma and abs(a1["pair_shift_px"]) < 0.05
          and a1["line_common_rms_nm"] < 0.3 * sigma and a1["mostly_noise"] == 0.0)
    report("1", ok, f"h (Sq {sq} nm, 3.5 px) + white noise {sigma} nm per pass, E = 0: noise_rms "
                    f"{a1['noise_rms_nm']:.4f} nm (tol 5 %), signal_rms {a1['signal_rms_nm']:.4f} nm (tol 5 % of Sq), "
                    f"tracking_rms {a1['tracking_rms_nm']:.4f} nm, pair_shift {a1['pair_shift_px']:+.4f} px, "
                    f"line_common {a1['line_common_rms_nm']:.4f} nm (raw {a1['line_common_raw_rms_nm']:.4f}; true std "
                    f"of the surface's line means {math.sqrt(true_vs):.4f}), err_est {a1['err_est_nm']:.4f} nm, "
                    f"snr_est {a1['snr_est']:.2f}, lambda {a1['lambda_nm']:.1f} nm, lambda_pair "
                    f"{a1['lambda_pair_nm']:.1f} nm")

    # (2) first-order lag, no noise --------------------------------------------------------------------------
    delta = 2.0
    T2, R2 = _lagged(h, delta, +1), _lagged(h, delta, -1)
    a2 = analyse(T2, R2, h - T2, h - R2, pixel_size_nm=px)
    t2 = truth(T2, R2, h, pixel_size_nm=px)
    trk_true = math.sqrt(0.5 * (_rms((h - T2)[:, 8:-8]) ** 2 + _rms((h - R2)[:, 8:-8]) ** 2))
    ok = (within(a2["tracking_rms_nm"], trk_true, 0.05) and within(a2["lag_px"], delta, 0.10)
          and a2["pair_shift_px"] > 0 and a2["noise_rms_nm"] < 0.1 * trk_true
          and within(a2["err_est_nm"], t2["true_err_ideal_plane_nm"], 0.10)
          and within(a2["tracking_h_rms_nm"], trk_true, 0.25) and within(a2["signal_rms_nm"], sq, 0.05)
          and within(a2["error_gain_fit"], 1.0, 0.01))
    report("2", ok, f"lag {delta} px (T causal in +x, R in -x), E = h - height, no noise: tracking_rms "
                    f"{a2['tracking_rms_nm']:.4f} nm vs rms(h - T) {trk_true:.4f} (tol 5 %); lag_px {a2['lag_px']:.3f} "
                    f"(tol 10 %; half the linear-phase shift: {a2['lag_lin_px']:.3f}), pair_shift "
                    f"{a2['pair_shift_px']:+.3f} px; noise_rms {a2['noise_rms_nm']:.4f} nm; err_est "
                    f"{a2['err_est_nm']:.4f} vs true {t2['true_err_ideal_plane_nm']:.4f} nm (tol 10 %); height-only "
                    f"tracking_h_rms {a2['tracking_h_rms_nm']:.4f} nm (tol 25 %), err_est_h {a2['err_est_h_nm']:.4f} nm; "
                    f"signal_rms {a2['signal_rms_nm']:.4f}, signal_h_rms {a2['signal_h_rms_nm']:.4f} nm; lambda "
                    f"{a2['lambda_nm']:.1f} nm (true {t2['true_lambda_nm']:.1f}, 2 pi delta = "
                    f"{2 * math.pi * delta * px:.1f}); error_gain_fit {a2['error_gain_fit']:.3f}")

    # (3) white line offsets common to both passes -----------------------------------------------------------
    off = 0.3 * rng.standard_normal((shape[0], 1))
    a3 = analyse(h + nT + off, h + nR + off, zero, zero, pixel_size_nm=px)
    t3 = truth(h + nT + off, h + nR + off, h, pixel_size_nm=px)
    ok = (within(a3["line_jump_rms_nm"], 0.3, 0.10) and within(a3["line_common_rms_nm"], 0.3, 0.10)
          and within(a3["noise_rms_nm"], a1["noise_rms_nm"], 0.05)
          and within(a3["err_est_nm"], t3["true_err_ideal_plane_nm"], 0.10)
          and within(t3["true_err_ideal_lines_nm"], sigma, 0.05))
    report("3", ok, f"case 1 + line offsets (std 0.3 nm, drawn {float(off.std()):.4f}) on both passes: line_jump "
                    f"{a3['line_jump_rms_nm']:.4f}, line_common {a3['line_common_rms_nm']:.4f} nm (tol 10 %); noise_rms "
                    f"{a3['noise_rms_nm']:.4f} nm (case 1: {a1['noise_rms_nm']:.4f}); err_est {a3['err_est_nm']:.4f} vs "
                    f"true {t3['true_err_ideal_plane_nm']:.4f} nm (tol 10 %; true after line levelling "
                    f"{t3['true_err_ideal_lines_nm']:.4f}); err_est_nolines {a3['err_est_nolines_nm']:.4f}, err_est_jump "
                    f"{a3['err_est_jump_nm']:.4f} nm; pair_diff_rms {a3['pair_diff_rms_nm']:.4f} nm (blind to the offsets)")

    # (4) smoothing must not improve a ratio metric ----------------------------------------------------------
    a4 = analyse(gaussian_filter1d(h + nT, 1.5, axis=1), gaussian_filter1d(h + nR, 1.5, axis=1), zero, zero,
                 pixel_size_nm=px)
    ok = (within(a4["lambda_pair_nm"], a1["lambda_pair_nm"], 0.15) and a4["pair_noise_rms_nm"] < 0.8 * a1["pair_noise_rms_nm"])
    report("4", ok, f"case 1 smoothed along x (Gaussian, 1.5 px): lambda_pair {a1['lambda_pair_nm']:.2f} -> "
                    f"{a4['lambda_pair_nm']:.2f} nm (tol 15 %), snr_pair {a1['snr_pair']:.2f} -> {a4['snr_pair']:.2f}, "
                    f"bits_pair_per_um {a1['bits_pair_per_um']:.1f} -> {a4['bits_pair_per_um']:.1f}; the absolute "
                    f"numbers do improve: pair_noise_rms {a1['pair_noise_rms_nm']:.4f} -> {a4['pair_noise_rms_nm']:.4f} "
                    f"nm, pair_diff_rms {a1['pair_diff_rms_nm']:.4f} -> {a4['pair_diff_rms_nm']:.4f} nm, pair_corr "
                    f"{a1['pair_corr']:.3f} -> {a4['pair_corr']:.3f}")

    # (5) noise only -----------------------------------------------------------------------------------------
    a5 = analyse(nT, nR, zero, zero, pixel_size_nm=px)
    a5h = analyse(nT, nR, pixel_size_nm=px)
    ok = (a5["mostly_noise"] == 1.0 and a5["snr_est"] < 0.2 and a5h["mostly_noise"] == 1.0 and a5h["snr_est_h"] < 0.2
          and within(a5["noise_rms_nm"], sigma, 0.05) and within(a5["lambda_nm"], 484 * px, 1e-9))
    report("5", ok, f"noise only: mostly_noise {a5['mostly_noise']:.0f}, snr_est {a5['snr_est']:.4f} (height-only "
                    f"{a5h['snr_est_h']:.4f}), noise_rms {a5['noise_rms_nm']:.4f} nm, signal_rms "
                    f"{a5['signal_rms_nm']:.4f} nm (floor left by the debiasing), lambda {a5['lambda_nm']:.0f} nm = scan "
                    f"width, lag_px {a5['lag_px']}, pair_corr {a5['pair_corr']:+.4f}")

    # (6) the feedback simulator -----------------------------------------------------------------------------
    from copilot.sim.afm_sim import LoopParams, NoiseParams, scan_image

    res = {}
    for Ki in (500.0, 8000.0):
        s = scan_image(h, pixel_size_nm=px, line_rate_hz=2.0, loop=LoopParams(Ki=Ki), noise=NoiseParams(), scan_seed=7)
        a = analyse(s["height_trace"], s["height_retrace"], s["error_trace"], s["error_retrace"], pixel_size_nm=px)
        res[Ki] = (a, truth(s["height_trace"], s["height_retrace"], h, pixel_size_nm=px))
    ok = (all(within(a["err_est_nm"], t["true_err_ideal_plane_nm"], 0.25) for a, t in res.values())
          and res[500.0][0]["err_est_nm"] > res[8000.0][0]["err_est_nm"])
    report("6", ok, "afm_sim, 500 x 500, 2 nm/px, 2 Hz, default noise; " + "; ".join(
        f"Ki {Ki:.0f}: err_est {a['err_est_nm']:.4f} vs true {t['true_err_ideal_plane_nm']:.4f} nm (tol 25 %), "
        f"height-only err_est_h {a['err_est_h_nm']:.4f}, noise {a['noise_rms_nm']:.4f}, tracking "
        f"{a['tracking_rms_nm']:.4f} (height-only {a['tracking_h_rms_nm']:.4f}), line_common "
        f"{a['line_common_rms_nm']:.4f}, line_jump {a['line_jump_rms_nm']:.4f} nm, lag {a['lag_px']:.2f} px (predicted "
        f"{2 * 500 * 2.0 / Ki:.2f}), lambda {a['lambda_nm']:.1f} nm (true {t['true_lambda_nm']:.1f}), snr_est "
        f"{a['snr_est']:.1f} (true {t['true_snr']:.1f}), pair_diff_rms {a['pair_diff_rms_nm']:.4f} nm, error_gain_fit "
        f"{a['error_gain_fit']:.3f}" for Ki, (a, t) in res.items()))

    dt_all = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt_all:.0f} s)")
        return 1
    print(f"all checks passed ({dt_all:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
