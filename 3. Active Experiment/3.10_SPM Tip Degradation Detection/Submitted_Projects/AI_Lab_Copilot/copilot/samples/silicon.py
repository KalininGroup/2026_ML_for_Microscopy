"""Rough silicon: a random granular surface and loop / noise presets calibrated to Nanosurf's "Roughness
silicon" dataset (challenge 1.12; numbers and their definitions in
`knowledge_base/concepts/nanosurf-roughness-silicon-dataset.md`).

    surface = silicon_surface((500, 500), 2.0, seed=1)             # true surface, nm
    out = silicon_scan(seed=1)                                     # simulated scan with the dataset's settings
    stats = scan_statistics(out["height_trace"], out["height_retrace"], out["error_trace"])

Units: lengths in nm, times in s, arrays [row y = slow axis, column x = fast axis] (`copilot.contracts`).

Surface model. A stationary, isotropic Gaussian random field, made by filtering white noise in the Fourier
domain (FFT on a padded grid, cropped, so the surface is not periodic). Its 2D power spectrum is the
K-correlation (von Karman / Matern) form

    W(k) ~ (1 + (k l)^2 / (2 nu))^-(nu + 1),      k = 2 pi * spatial frequency,   nu = 4 (`SPECTRUM_NU`)

flat below k ~ 1 / l (no long waves: the surface is "granular") and falling as k^-10 above, which is close
to a Gaussian spectrum but with a slightly longer correlation tail. Its autocorrelation is the Matern
function rho(r) = 2^(1 - nu) / Gamma(nu) * s^nu * K_nu(s), s = sqrt(2 nu) r / l. `corr_nm` is the distance
at which rho falls to 1 / e, the definition used for the dataset; l follows from it (l = corr_nm / 1.41 for
nu = 4). nu = 4 was chosen because, after dilation by the 10 nm tip, it reproduces the slow-axis
autocorrelation of the real images (trace x retrace cross-covariance, lags 1-4 px: 0.77-0.82, 0.38-0.44,
0.15-0.18, 0.05-0.07) better than a Gaussian spectrum (0.78, 0.39, 0.13, 0.03).
The field is band-limited at the pixel Nyquist frequency: `corr_nm` below about 1.5 pixels cannot be
represented and comes out longer than requested.

What the dataset shows and how the presets reproduce it (all 40 files: WaveMode, 1 x 1 um, 500 x 500 px,
2 nm/px, line rate 2 Hz, I-only loop, 10 nm probe):
- The images are not isotropic. Along the slow axis the correlation length is about 4 nm (the tip-dilated
  surface); along the fast axis it is 6-8 nm, because the loop low-passes each line. Trace and retrace are
  shifted against each other by 1-3 px, i.e. the loop lags by 0.5-1.5 px per direction. `SILICON_LOOP`
  (Ki only) is set for a 1 px lag per direction; the dataset's "correlation length 6-8 nm" is the fast-axis
  value. Hence `silicon_scan` uses a true surface with corr_nm = 3.7, not the 7.0 of `silicon_surface`.
- Trace/retrace noise is mostly loop-filtered sensor noise: the difference spectrum is flat at about
  3 pm/sqrt(Hz) up to the loop bandwidth and falls above it (`sensor_pm_rthz`); a small white floor of about
  10 pm remains at the pixel Nyquist frequency (`readout_nm`).
- The line offsets wander slowly (rms 0.25-1.1 nm over a frame after plane removal, steps between
  neighbouring lines about 50-80 pm rms) with occasional larger single jumps. The wander is modelled by the
  simulator's low-frequency distance noise restricted to 1-4 mHz (`flicker_nm`, `flicker_band_hz`); discrete
  jumps are not available in the simulator and are not imitated here.
- The simulator's loop is a contact-mode loop, the data is WaveMode. The error channel therefore is not
  calibrated: here it is the loop's tracking error (dz/dt) / Ki plus sensor noise.

Self-check (statistics of simulated scans against the dataset's ranges, determinism, surface statistics),
from the repo root, about 15 s:

    conda run -n microhack python -m copilot.samples.silicon
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict
from functools import lru_cache

import numpy as np
from scipy import fft as sfft
from scipy import optimize, special

from copilot.contracts import TipParams
from copilot.samples.scan import scan_sample
from copilot.sim.afm_sim import LoopParams, NoiseParams

__all__ = ["silicon_surface", "silicon_scan", "scan_statistics", "matern_correlation", "SPECTRUM_NU",
           "SILICON_TIP", "SILICON_LOOP", "SILICON_NOISE", "SILICON_SCAN_SQ_NM", "SILICON_SCAN_CORR_NM",
           "SILICON_TARGETS"]

SPECTRUM_NU = 4.0                 # smoothness of the K-correlation spectrum (see module docstring)

# Probe of the dataset: Nanosurf WM0.3PTD, nominal tip radius 10 nm. The cone half-angle is not in the
# files; 20 deg is a typical value for an etched silicon tip (assumption). It has no effect on this
# sample: the relief (below 2 nm) only ever touches the spherical cap, which is 6.6 nm high.
SILICON_TIP = TipParams(radius_nm=10.0, half_angle_deg=20.0)

# True-surface parameters used by `silicon_scan`, chosen so that the MEASURED image (after tip, loop and
# noise) has the dataset's statistics. The announced defaults of `silicon_surface` (0.2, 7.0) stay as is.
SILICON_SCAN_SQ_NM = 0.24
SILICON_SCAN_CORR_NM = 3.7

# I-only loop as in the files (P = D = 0). Ki = 1400 1/s is a time constant of 0.71 ms = 1.4 px at 2 Hz
# and 500 px. Setpoint, detector range, piezo and controller clock are the simulator's defaults.
SILICON_LOOP = LoopParams(Kp=0.0, Ki=1400.0, Kd=0.0)

# sensor_pm_rthz: plateau of the trace-retrace difference spectrum. readout_nm: white floor at Nyquist.
# flicker: slow line-offset wander (two components, corner frequencies 0.5 and 2 mHz, i.e. correlation
# times of 320 s and 80 s against a frame time of 255 s). drift: removed by the plane, kept small.
# No vibration line: the dataset has no clear one (a weak 40-52 Hz bump in one session only).
SILICON_NOISE = NoiseParams(sensor_pm_rthz=3.4, readout_nm=0.010, vibration=(), drift_nm_s=0.002,
                            flicker_nm=0.8, flicker_band_hz=(5e-4, 2e-3))

# Dataset ranges over all 40 files (name: (low, high, unit, gated in the self-check)). Definitions as in
# `scan_statistics`. Not gated: quantities the contact-mode simulator is not expected to reproduce.
SILICON_TARGETS = {
    "sq_nm": (0.17, 0.22, "nm", True),
    "corr_length_nm": (6.0, 8.0, "nm", True),
    "trace_retrace_corr": (0.82, 0.93, "", True),
    "trace_retrace_diff_pm": (80.0, 110.0, "pm", True),
    "sigma_pm": (60.0, 75.0, "pm", True),
    "adjacent_line_diff_pm": (131.0, 174.0, "pm", True),
    "sq_over_sigma": (2.4, 3.7, "", True),
    "sq_plane_only_nm": (0.25, 1.12, "nm", True),
    "error_rms_nm": (0.17, 0.23, "nm", False),
}


# ----------------------------------------------------------------------------------------------------------
# surface
# ----------------------------------------------------------------------------------------------------------
def matern_correlation(r_over_l, nu: float = SPECTRUM_NU) -> np.ndarray:
    """Autocorrelation rho(r) of the surface model at r / l (1 at r = 0)."""
    x = np.sqrt(2.0 * nu) * np.abs(np.asarray(r_over_l, dtype=np.float64))
    with np.errstate(invalid="ignore", over="ignore"):
        rho = 2.0 ** (1.0 - nu) / special.gamma(nu) * x ** nu * special.kv(nu, x)
    return np.where(x < 1e-8, 1.0, rho)


@lru_cache(maxsize=None)
def _e_fold(nu: float) -> float:
    """r / l at which the autocorrelation is 1 / e."""
    return float(optimize.brentq(lambda x: float(matern_correlation(x, nu)) - math.exp(-1.0), 1e-3, 20.0))


def silicon_surface(shape, pixel_size_nm, seed, sq_nm=0.2, corr_nm=7.0) -> np.ndarray:
    """True surface, float64 (ny, nx), nm, zero mean. Isotropic granular random roughness with rms `sq_nm`
    and lateral correlation length `corr_nm`. Deterministic in `seed` (use np.random.SeedSequence / PCG64,
    no global RNG).

    Spectrum: K-correlation with nu = `SPECTRUM_NU` (module docstring); `corr_nm` is the 1/e distance of
    the autocorrelation. Mean and rms of the returned array are exact (the sample is rescaled), so two
    seeds differ in pattern, not in Sq. The pattern depends on all arguments except `sq_nm`, which only
    scales it.
    """
    ny, nx = (int(n) for n in shape)
    px, sq, corr = float(pixel_size_nm), float(sq_nm), float(corr_nm)
    if ny < 1 or nx < 1:
        raise ValueError("shape must be (ny, nx) with at least one pixel each")
    if not (px > 0 and math.isfinite(px) and corr > 0 and math.isfinite(corr) and sq >= 0 and math.isfinite(sq)):
        raise ValueError("pixel_size_nm and corr_nm must be positive, sq_nm >= 0, all finite")
    scale = corr / _e_fold(SPECTRUM_NU)                           # l of the spectrum, nm
    pad = int(math.ceil(8.0 * corr / px))                         # opposite edges end up uncorrelated
    py, pxn = sfft.next_fast_len(ny + pad, real=True), sfft.next_fast_len(nx + pad, real=True)
    ky = 2.0 * np.pi * sfft.fftfreq(py, px)[:, None]
    kx = 2.0 * np.pi * sfft.rfftfreq(pxn, px)[None, :]
    amplitude = (1.0 + (kx * kx + ky * ky) * (scale * scale / (2.0 * SPECTRUM_NU))) ** (-0.5 * (SPECTRUM_NU + 1.0))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    white = rng.standard_normal((py, pxn))
    field = sfft.irfft2(sfft.rfft2(white) * amplitude, s=(py, pxn))[:ny, :nx]
    field = field - field.mean()
    rms = float(np.sqrt(np.mean(field * field)))
    return np.ascontiguousarray(field * (sq / rms) if rms > 0 else np.zeros_like(field))


# ----------------------------------------------------------------------------------------------------------
# scan
# ----------------------------------------------------------------------------------------------------------
def silicon_scan(seed=0, *, shape=(500, 500), pixel_size_nm=2.0, line_rate_hz=2.0, sq_nm=SILICON_SCAN_SQ_NM,
                 corr_nm=SILICON_SCAN_CORR_NM, tip=SILICON_TIP, loop=SILICON_LOOP, noise=SILICON_NOISE,
                 scan_seed=None, **kw) -> dict:
    """A simulated scan of rough silicon with the dataset's settings (1 x 1 um, 500 x 500 px, 2 Hz).

    seed: surface seed. scan_seed: noise seed of the scan; None uses `seed` (the two draw from different
    SeedSequence children, so they are independent). sq_nm, corr_nm: TRUE surface (`silicon_surface`); the
    defaults make the measured image match the dataset. kw goes to `scan_sample` (speed, dwell, gains,
    turnaround_s, fixed_line_time).

    Returns the `scan_sample` dict: truth (surface, ideal = surface dilated by the tip, tips, kernels,
    line_kernel, pixel_size_nm) and the recorded channels (height_trace, height_retrace, error_trace,
    error_retrace, t_*, lost_*, per-line diagnostics), plus "meta": the generator arguments, JSON-able
    through `copilot.contracts` (fits `ScanHeader.meta`).
    """
    scan_seed = seed if scan_seed is None else scan_seed
    surface = silicon_surface(shape, pixel_size_nm, seed, sq_nm=sq_nm, corr_nm=corr_nm)
    out = scan_sample(surface, tip, pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz, loop=loop, noise=noise,
                      scan_seed=scan_seed, **kw)
    out["meta"] = {"sample": "silicon", "surface_seed": seed, "scan_seed": scan_seed, "sq_nm": float(sq_nm),
                   "corr_nm": float(corr_nm), "spectrum_nu": SPECTRUM_NU, "line_rate_hz": line_rate_hz,
                   "tip": tip, "loop": asdict(loop or LoopParams()), "noise": asdict(noise or NoiseParams())}
    return out


# ----------------------------------------------------------------------------------------------------------
# statistics, defined as for the dataset
# ----------------------------------------------------------------------------------------------------------
def _plane_level(z: np.ndarray) -> np.ndarray:
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    basis = np.c_[np.ones(z.size), xx.ravel(), yy.ravel()]
    coef, *_ = np.linalg.lstsq(basis, z.ravel(), rcond=None)
    return z - (basis @ coef).reshape(z.shape)


def _autocorrelation(z: np.ndarray, axis: int) -> np.ndarray:
    """Mean autocorrelation of the lines along `axis` (each line's mean removed), lags 0 .. n-1, rho(0) = 1."""
    z = np.moveaxis(z, axis, 1)
    n = z.shape[1]
    spec = np.abs(np.fft.rfft(z - z.mean(axis=1, keepdims=True), n=2 * n, axis=1)) ** 2
    ac = np.fft.irfft(spec, axis=1)[:, :n].mean(axis=0)
    return ac / ac[0]


def _surface_autocorrelation(z: np.ndarray) -> np.ndarray:
    """Autocorrelation of a zero-mean surface, averaged over both axes, normalised by the overlap at each
    lag. Unlike `_autocorrelation` it keeps the line means: removing them biases the 1/e length of short
    lines low (by 6 % at 500 px and 12 px correlation, mean of 40 seeds), which is an estimator effect."""
    out = 0.0
    for a in (z, z.T):
        n = a.shape[1]
        ac = np.fft.irfft(np.abs(np.fft.rfft(a, n=2 * n, axis=1)) ** 2, axis=1)[:, :n].mean(axis=0)
        out = out + ac / (n - np.arange(n))
    return out / out[0]


def _e_fold_lag(ac: np.ndarray) -> tuple[int, float]:
    """First lag with ac < 1/e (the dataset's definition) and the linearly interpolated crossing."""
    below = np.nonzero(ac < math.exp(-1.0))[0]
    if below.size == 0:
        return ac.size, float(ac.size)
    i = int(below[0])
    return i, i - 1 + (ac[i - 1] - math.exp(-1.0)) / (ac[i - 1] - ac[i])


def scan_statistics(height_trace, height_retrace, error_trace=None, *, pixel_size_nm: float = 2.0,
                    max_shift_px: int = 10, crop_px: int = 20) -> dict:
    """The dataset page's per-file numbers for one frame (same steps as the exploration script).

    Both height images: least-squares plane removed, then each line's mean removed. The retrace is rolled
    along the fast axis by the integer shift (|shift| <= max_shift_px) that maximises its correlation with
    the trace, both cropped by `crop_px` columns at each side. Returns floats:
      sq_nm: std of the levelled trace.                 sq_plane_only_nm: std after the plane only.
      corr_length_px: first fast-axis lag at which the mean line autocorrelation of the trace is below
        1/e (an integer, as in the dataset table); corr_length_nm = that times the pixel size;
        corr_length_interp_px: the same crossing, linearly interpolated; corr_length_slow_px: interpolated
        crossing along the slow axis (shows the tip-dilated surface without the loop's low-pass).
      trace_retrace_shift_px, trace_retrace_corr: best shift and the correlation there.
      trace_retrace_diff_pm: std of (trace - shifted retrace), cropped, line means removed.
      sigma_pm = trace_retrace_diff_pm / sqrt(2); sq_over_sigma.
      adjacent_line_diff_pm, adjacent_pixel_diff_pm: std of the differences of neighbouring lines / pixels.
      line_offset_rms_nm: std of the line means after the plane only; line_step_rms_pm, line_step_max_pm:
        rms and largest absolute difference of the means of neighbouring lines.
      error_rms_nm: std of `error_trace` (NaN if not given).
    """
    ht = np.asarray(height_trace, dtype=np.float64)
    hr = np.asarray(height_retrace, dtype=np.float64)
    if ht.ndim != 2 or ht.shape != hr.shape or min(ht.shape) < 4:
        raise ValueError("height_trace and height_retrace must be 2D images of the same shape")
    plane_t, plane_r = _plane_level(ht), _plane_level(hr)
    trace = plane_t - plane_t.mean(axis=1, keepdims=True)
    retrace = plane_r - plane_r.mean(axis=1, keepdims=True)
    nx = ht.shape[1]
    crop = min(int(crop_px), nx // 4)
    cols = slice(crop, nx - crop)
    best_r, best_s = -2.0, 0
    for s in range(-int(max_shift_px), int(max_shift_px) + 1):
        r = float(np.corrcoef(trace[:, cols].ravel(), np.roll(retrace, s, axis=1)[:, cols].ravel())[0, 1])
        if r > best_r:
            best_r, best_s = r, s
    diff = (trace - np.roll(retrace, best_s, axis=1))[:, cols]
    diff = diff - diff.mean(axis=1, keepdims=True)
    lag, lag_interp = _e_fold_lag(_autocorrelation(trace, 1))
    _, lag_slow = _e_fold_lag(_autocorrelation(trace.T, 1))
    means = plane_t.mean(axis=1)
    steps = np.diff(means)
    sq, sigma = float(trace.std()), float(diff.std()) / math.sqrt(2.0)
    return {
        "sq_nm": sq,
        "sq_plane_only_nm": float(plane_t.std()),
        "corr_length_px": float(lag),
        "corr_length_nm": float(lag) * float(pixel_size_nm),
        "corr_length_interp_px": float(lag_interp),
        "corr_length_slow_px": float(lag_slow),
        "trace_retrace_shift_px": float(best_s),
        "trace_retrace_corr": best_r,
        "trace_retrace_diff_pm": 1e3 * float(diff.std()),
        "sigma_pm": 1e3 * sigma,
        "sq_over_sigma": sq / sigma if sigma > 0 else math.inf,
        "adjacent_line_diff_pm": 1e3 * float(np.diff(trace, axis=0).std()),
        "adjacent_pixel_diff_pm": 1e3 * float(np.diff(trace, axis=1).std()),
        "line_offset_rms_nm": float(means.std()),
        "line_step_rms_pm": 1e3 * float(steps.std()),
        "line_step_max_pm": 1e3 * float(np.abs(steps).max()),
        "error_rms_nm": float(np.std(error_trace)) if error_trace is not None else math.nan,
    }


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _self_check() -> int:
    import time

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    # (a) true surface: rms, mean, autocorrelation against the model, speed -----------------------------------
    for tag, px, sq, corr in (("a1", 2.0, 0.2, 7.0), ("a2", 2.0, SILICON_SCAN_SQ_NM, SILICON_SCAN_CORR_NM),
                              ("a3", 1.0, 1.5, 12.0)):
        s = silicon_surface((500, 500), px, 3, sq, corr)
        ac = np.mean([_surface_autocorrelation(silicon_surface((500, 500), px, sd, sq, corr)) for sd in range(8)],
                     axis=0)
        lags = np.arange(1, 1 + int(math.ceil(2 * corr / px)))
        model = matern_correlation(lags * px / (corr / _e_fold(SPECTRUM_NU)))
        dev = float(np.abs(ac[lags] - model).max())
        length = _e_fold_lag(ac)[1] * px
        ok = (s.shape == (500, 500) and s.dtype == np.float64 and abs(s.mean()) < 1e-12
              and abs(s.std() / sq - 1) < 1e-9 and dev < 0.03 and abs(length / corr - 1) < 0.06)
        report(tag, ok, f"true surface 500 x 500, {px:g} nm/px, requested Sq {sq:g} nm, corr {corr:g} nm: Sq "
                        f"{s.std():.6f} nm, mean {s.mean():.1e} nm; mean of 8 seeds: 1/e length {length:.2f} nm (tol 6 %), max "
                        f"|autocorrelation - model| over lags 1-{lags[-1]} px {dev:.3f} (tol 0.03)")
    t = time.perf_counter()
    silicon_surface((500, 500), 2.0, 4)
    t_surface = time.perf_counter() - t
    report("a4", t_surface < 1.0, f"surface generation 500 x 500: {1e3 * t_surface:.0f} ms (limit 1 s)")

    # (b) determinism ---------------------------------------------------------------------------------------
    s1, s2, s3 = (silicon_surface((120, 150), 2.0, sd) for sd in (11, 11, 12))
    small = dict(shape=(24, 160))
    r1, r2, r3, r4 = (silicon_scan(sd, scan_seed=sc, **small) for sd, sc in ((5, None), (5, None), (6, None), (5, 9)))
    arrays = ("surface", "ideal", "height_trace", "height_retrace", "error_trace", "error_retrace")
    ok = (np.array_equal(s1, s2) and not np.array_equal(s1, s3) and abs(np.corrcoef(s1.ravel(), s3.ravel())[0, 1]) < 0.1
          and all(np.array_equal(r1[k], r2[k]) for k in arrays)
          and not np.array_equal(r1["surface"], r3["surface"])
          and not np.array_equal(r1["height_trace"], r3["height_trace"])
          and np.array_equal(r1["surface"], r4["surface"]) and np.array_equal(r1["ideal"], r4["ideal"])
          and not np.array_equal(r1["height_trace"], r4["height_trace"])
          and np.array_equal(silicon_surface((40, 40), 2.0, 1, sq_nm=0.4), 2 * silicon_surface((40, 40), 2.0, 1)))
    report("b", ok, "same seed: surface and all scan channels bit-identical; other seed: different surface "
                    f"(correlation {np.corrcoef(s1.ravel(), s3.ravel())[0, 1]:+.3f}) and scan; same seed with "
                    "another scan_seed: same surface and ideal, different noise; sq_nm only scales the surface")

    # (c) simulated scans against the dataset ----------------------------------------------------------------
    rows = ("sq_nm", "corr_length_nm", "trace_retrace_corr", "trace_retrace_diff_pm", "sigma_pm",
            "adjacent_line_diff_pm", "sq_over_sigma", "sq_plane_only_nm", "error_rms_nm")
    extra = ("trace_retrace_shift_px", "corr_length_interp_px", "corr_length_slow_px", "adjacent_pixel_diff_pm",
             "line_offset_rms_nm", "line_step_rms_pm", "line_step_max_pm")
    seeds = (0, 1, 2)
    stats, t_scan = [], []
    lost = 0.0
    for sd in seeds:
        t = time.perf_counter()
        out = silicon_scan(sd)
        t_scan.append(time.perf_counter() - t)
        stats.append(scan_statistics(out["height_trace"], out["height_retrace"], out["error_trace"],
                                     pixel_size_nm=out["pixel_size_nm"]))
        lost = max(lost, float(out["out_of_contact_frac"].max()))
        stats[-1]["ideal_sq_nm"] = float(out["ideal"].std())
    print(f"\nsilicon_scan defaults (true surface Sq {SILICON_SCAN_SQ_NM} nm, corr {SILICON_SCAN_CORR_NM} nm; "
          f"500 x 500 px, 2 nm/px, 2 Hz) against the dataset's range over 40 files:")
    print(f"  {'statistic':24s}" + "".join(f"{'seed ' + str(sd):>10s}" for sd in seeds) + "   target")
    out_of_range = []
    for name in rows:
        lo, hi, unit, gated = SILICON_TARGETS[name]
        vals = [st[name] for st in stats]
        inside = all(lo <= v <= hi for v in vals)
        if gated and not inside:
            out_of_range.append(name)
        mark = "ok" if inside else ("OUT" if gated else "out (not gated)")
        print(f"  {name:24s}" + "".join(f"{v:10.3f}" for v in vals) + f"   {lo:g}-{hi:g} {unit}  {mark}")
    for name in extra + ("ideal_sq_nm",):
        print(f"  {name:24s}" + "".join(f"{st[name]:10.3f}" for st in stats) + "   (not a target)")
    print("  dataset, three files looked at: trace/retrace shift 1-3 px; slow-axis 1/e length about 2.2 px;\n"
          "  adjacent-pixel difference 71-133 pm; line-offset rms 0.34-0.93 nm, steps 46-78 pm rms, largest step\n"
          "  190-574 pm (heavy-tailed: single jumps, which the simulator's Gaussian wander does not make).\n"
          "  error_rms_nm: the data is WaveMode, the simulator a contact-mode loop; not expected to match.\n")
    report("c", not out_of_range and lost == 0.0,
           f"{len(seeds)} seeds, {len(rows) - 1} gated statistics inside the dataset's ranges"
           + ("" if not out_of_range else f" EXCEPT {', '.join(out_of_range)}")
           + f"; out of contact {100 * lost:.2f} % of samples; time per scan "
           + "/".join(f"{v:.1f}" for v in t_scan) + " s (first includes JIT loading)")

    dt_all = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt_all:.0f} s)")
        return 1
    print(f"({dt_all:.0f} s)")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
