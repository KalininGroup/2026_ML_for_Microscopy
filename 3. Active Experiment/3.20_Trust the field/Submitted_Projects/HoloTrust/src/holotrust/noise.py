"""Truth-free noise budget for one off-axis object/reference hologram pair.

The idea: the detector noise level can be read from the hologram's own Fourier
spectrum, in regions that hold neither the centre band nor a sideband. That
noise is pushed through the *same* reconstruction the measurement uses
(parametric bootstrap), giving per-pixel phase and gradient uncertainty maps,
the uncertainty of the scalar measurement, a bias estimate and a check for the
low-signal regime where phase wrapping makes averaging unreliable.

No ground truth, gain calibration or repeated frames are needed. Assumptions
(tested in the notebook, not assumed true): detector noise is approximately
white near the carrier frequency and its variance scales with local intensity
(Poisson-like, any gain). Correlated detector noise, fixed-pattern noise and
reference bias are NOT captured here; they appear as excess scatter between
repeats (see ``decide.py``) or remain unidentifiable without a vacuum check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from holo_challenge.core import sideband_wave, measurement


def _freq_grid(shape):
    h, w = shape
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    return np.broadcast_arrays(fy[:, None], fx[None, :])


def noise_mask(shape, carrier, radius):
    """Fourier bins that should contain only noise.

    Excludes the centre band, both sidebands, the second harmonics of the
    fringes, and the two axis lines where non-periodic image edges leak.
    Restricted to an annulus around the carrier spatial frequency so that a
    detector MTF that colours the noise is sampled where the signal lives.
    """
    fy, fx = _freq_grid(shape)
    cy, cx = carrier
    k = np.hypot(fy, fx)
    kc = np.hypot(cy, cx)
    keep = (k > kc - 1.5 * radius) & (k < kc + 1.5 * radius)
    keep &= k > 2.5 * radius
    for my, mx in ((cy, cx), (-cy, -cx), (2 * cy, 2 * cx), (-2 * cy, -2 * cx)):
        keep &= np.hypot(fy - my, fx - mx) > 2.0 * radius
    keep &= (np.abs(fy) > 2) & (np.abs(fx) > 2)
    return keep


def noise_variance(image, carrier, radius):
    """White-equivalent per-pixel noise variance from the spectral floor.

    For white noise of variance s2, |FFT|^2 / N is exponentially distributed
    with mean s2; the median / ln 2 is a robust estimate that ignores the few
    bins with residual signal.
    """
    image = np.asarray(image, float)
    spec = np.abs(np.fft.fft2(image - image.mean())) ** 2 / image.size
    mask = noise_mask(image.shape, carrier, radius)
    if mask.sum() < 50:
        raise ValueError("Too few noise-only Fourier bins for this carrier/aperture")
    return float(np.median(spec[mask]) / np.log(2))


def model_hologram(image, carrier, radius):
    """Band-limited noise-reduced model: centre band plus both sidebands."""
    image = np.asarray(image, float)
    fy, fx = _freq_grid(image.shape)
    cy, cx = carrier
    keep = np.hypot(fy, fx) <= radius
    keep |= np.hypot(fy - cy, fx - cx) <= radius
    keep |= np.hypot(fy + cy, fx + cx) <= radius
    model = np.real(np.fft.ifft2(np.fft.fft2(image) * keep))
    floor = max(1e-6, 0.01 * float(image.mean()))
    return np.clip(model, floor, None)


def _phase(obj, ref, carrier, radius):
    ow, ov = sideband_wave(obj, carrier, radius)
    rw, rv = sideband_wave(ref, carrier, radius)
    ph = np.unwrap(np.unwrap(np.angle(ow * np.conj(rw)), axis=0), axis=1)
    return ph - ph.mean(), ow, rw, min(ov, rv)


@dataclass
class PairBudget:
    """Noise budget of one object/reference pair (all values in radians)."""

    sigma_measurement: float  # sd of the scalar measurement from noise
    bias_measurement: float  # bootstrap mean minus model-pair value
    wrap_fraction: float  # replicas whose measurement jumped > 1 rad
    phase_sd_map: np.ndarray = field(repr=False)
    grad_sd_map: np.ndarray = field(repr=False)  # sd of |grad| error, rad/px
    noise_gain_obj: float = 0.0  # noise variance / mean intensity
    noise_gain_ref: float = 0.0
    sideband_snr: float = 0.0  # min of object and reference sideband SNR
    sideband_snr_obj: float = 0.0  # mean |sideband| / aperture-filtered noise sd
    sideband_snr_ref: float = 0.0


def pair_budget(
    obj,
    ref,
    *,
    carrier=(0, 28),
    radius=8,
    n_boot=24,
    seed=0,
    measure=measurement,
):
    """Parametric bootstrap of the exact reconstruction for one pair."""
    obj = np.asarray(obj, float)
    ref = np.asarray(ref, float)
    rng = np.random.default_rng(seed)
    mo, mr = model_hologram(obj, carrier, radius), model_hologram(ref, carrier, radius)
    vo, vr = noise_variance(obj, carrier, radius), noise_variance(ref, carrier, radius)
    if not (np.isfinite(vo) and np.isfinite(vr) and vo > 0 and vr > 0):
        # Noise-free or constant input: there is no noise evidence to budget,
        # so refuse rather than report a zero (or NaN) uncertainty.
        raise ValueError("No measurable detector noise floor (noise-free, constant or non-finite input)")
    go, gr = vo / max(obj.mean(), 1e-12), vr / max(ref.mean(), 1e-12)
    base, ow, rw, _ = _phase(mo, mr, carrier, radius)
    m0 = measure(base)
    by0, bx0 = np.gradient(base)
    values, phases, gerr = [], [], []
    so, sr = np.sqrt(go * mo), np.sqrt(gr * mr)
    for _ in range(n_boot):
        po = mo + so * rng.standard_normal(mo.shape)
        pr = mr + sr * rng.standard_normal(mr.shape)
        ph, *_ = _phase(po, pr, carrier, radius)
        values.append(measure(ph))
        d = ph - base
        phases.append(d - d.mean())
        gy, gx = np.gradient(ph)
        gerr.append((gy - by0) ** 2 + (gx - bx0) ** 2)
    values = np.array(values)
    jumps = np.abs(values - np.median(values)) > 1.0
    # Robust spread so that a few wrapped replicas do not dominate.
    mad = 1.4826 * np.median(np.abs(values - np.median(values)))
    sd = float(np.sqrt(max(np.var(values, ddof=1), mad**2)))
    # Sideband SNR: aperture-filtered noise amplitude vs sideband amplitude.
    aperture_power = _aperture_power(obj.shape, radius)
    # SNR of each sideband against its own filtered noise; the pair is only as
    # good as its weaker hologram (the starter likewise uses min visibility).
    snr_o = float(np.mean(np.abs(ow)) / max(np.sqrt(vo * aperture_power), 1e-12))
    snr_r = float(np.mean(np.abs(rw)) / max(np.sqrt(vr * aperture_power), 1e-12))
    snr = min(snr_o, snr_r)
    return PairBudget(
        sigma_measurement=sd,
        bias_measurement=float(np.mean(values[~jumps]) - m0) if (~jumps).any() else np.nan,
        wrap_fraction=float(jumps.mean()),
        phase_sd_map=np.sqrt(np.mean(np.square(phases), axis=0)),
        grad_sd_map=np.sqrt(np.mean(gerr, axis=0)),
        noise_gain_obj=float(go),
        noise_gain_ref=float(gr),
        sideband_snr=snr,
        sideband_snr_obj=snr_o,
        sideband_snr_ref=snr_r,
    )


def _aperture_power(shape, radius):
    """Fraction of white-noise variance passed by the starter's aperture."""
    fy, fx = _freq_grid(shape)
    d = np.hypot(fy, fx)
    a = np.where(
        d <= radius / 2,
        1.0,
        np.where(d < radius, 0.5 * (1 + np.cos(np.pi * (d - radius / 2) / (radius / 2))), 0.0),
    )
    return float(np.sum(a**2) / a.size)
