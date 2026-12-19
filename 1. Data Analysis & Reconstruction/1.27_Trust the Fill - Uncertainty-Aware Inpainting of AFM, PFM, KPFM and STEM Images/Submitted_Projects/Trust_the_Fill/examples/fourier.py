"""STEM lattice reconstruction with a slowly varying phase along the scan."""

import numpy as np
from scipy import fft, ndimage
from scipy.signal.windows import tukey

from trustfill.api import Input, Prediction


def _smooth(signal, visible):
    """Normalized convolution, with a broader estimate where support runs out."""
    estimate = 0.0
    for sigma in (24, 8, 3, 1.3):
        mass = ndimage.gaussian_filter(visible.astype(float), sigma, mode="constant")
        total = ndimage.gaussian_filter(signal, sigma, mode="constant")
        estimate = (total + 0.02 * estimate) / (mass + 0.02)
    return estimate


def _waves(shape, frequencies):
    """Complex carriers in (row, column) cycles/pixel, origin at top left."""
    fy, fx = np.asarray(frequencies).T
    rows = np.exp(2j * np.pi * np.outer(np.arange(shape[0]), fy))
    cols = np.exp(2j * np.pi * np.outer(np.arange(shape[1]), fx))
    return rows[:, None, :] * cols[None, :, :]


def _refine(spectrum, peak):
    """Log-parabolic interpolation of a local maximum between padded FFT bins."""
    shape = np.array(spectrum.shape)
    neighbors = np.eye(2, dtype=int)
    left, right = [
        np.log(np.maximum(spectrum[tuple(((peak + d) % shape).T)], 1e-15))
        for d in (-neighbors, neighbors)
    ]
    curvature = 2 * np.log(spectrum[tuple(peak)]) - left - right
    offset = 0.5 * (right - left) / np.maximum(curvature, 1e-12)
    return ((peak + offset) / shape + 0.5) % 1 - 0.5


def _coherent_projection(projection, minimum):
    """Return the complex sum if at least three quadrants support its phase."""
    h, w = projection.shape
    halves = np.add.reduceat(projection, [0, h // 2], axis=0)
    parts = np.add.reduceat(halves, [0, w // 2], axis=1)
    total = parts.sum()
    if abs(total) < minimum:
        return None
    relative = parts / total
    aligned = (relative.real > 0.04) & (abs(np.angle(relative)) < 1.25)
    return total if np.count_nonzero(aligned) >= 3 else None


def _peaks(z, visible, max_peaks):
    # Taper the measured extent, even if a scan stopped well before the last row.
    box = ndimage.find_objects(visible, max_label=1)[0]
    support = visible[box]
    h, w = support.shape
    weight = support * np.outer(tukey(h, 0.35), tukey(w, 0.35))
    mass = weight.sum()
    if min(h, w) < 12 or mass < 128:
        return [], "sparse"

    # Exclude slow background from peak detection. Zeros at gaps have no weight.
    density = ndimage.gaussian_filter(support.astype(float), 12)
    background = ndimage.gaussian_filter(z[box], 12) / np.maximum(density, 1e-12)
    signal = weight * (z[box] - background)
    shape = np.array([fft.next_fast_len(3 * n) for n in support.shape])
    window = abs(fft.fft2(weight, s=shape)) / mass
    amplitude = 2 * abs(fft.fft2(signal, s=shape)) / mass
    fy = fft.fftfreq(shape[0])[:, None]
    fx = fft.fftfreq(shape[1])[None, :]
    resolved = (h * fy) ** 2 + (w * fx) ** 2 >= 3**2
    if window[resolved].max() > 0.85:
        return [], "sampling_alias"

    # Only one of each conjugate pair. Raise the noise floor on sparse inputs.
    threshold = max(0.08, 8 * np.linalg.norm(weight) / mass)
    candidates = (
        resolved
        & ((fx > 0) | ((fx == 0) & (fy > 0)))
        & (abs(fy) < 0.47)
        & (fx < 0.47)
        & (window < 0.2)
        & (amplitude >= threshold)
        & (amplitude == ndimage.maximum_filter(amplitude, 7, mode="wrap"))
    )
    locations = np.argwhere(candidates)
    frequencies = []
    minimum = threshold * mass / 2
    for p in locations[np.argsort(-amplitude[candidates])[:64]]:
        f = _refine(amplitude, p)
        wave = _waves(signal.shape, [f])[..., 0]
        projection = _coherent_projection(signal * wave.conj(), minimum)
        if projection is not None:
            frequencies.append(f)
            if len(frequencies) == max_peaks:
                break
            # Subtract on the same window to suppress mask-induced side lobes.
            signal -= (2 / mass) * weight * (projection * wave).real

    if len(frequencies) < 2:
        return [], "weak_peaks"
    frequencies = np.asarray(frequencies)
    directions = frequencies / np.linalg.norm(frequencies, axis=1, keepdims=True)
    if np.min(abs(directions @ directions[0])) > 0.92:
        return [], "collinear"
    return frequencies, None


def _lattice(z, visible, frequencies, sigma):
    carriers = _waves(z.shape, frequencies)
    basis = np.concatenate(
        (np.ones((*z.shape, 1)), carriers.real, carriers.imag), axis=2
    )
    # Store only the observed contributions to the normal equations per row.
    measured = visible[..., None] * basis
    gram = measured.transpose(0, 2, 1) @ basis
    rhs = measured.transpose(0, 2, 1) @ z[..., None]
    identity = np.eye(basis.shape[-1])
    coef = np.linalg.solve(
        gram.sum(axis=0) + 0.001 * visible.sum() * identity, rhs.sum(axis=0)
    )

    # Local ridge fits shrink towards the global coefficients in gaps.
    def pool(a):
        return ndimage.gaussian_filter1d(a, sigma, axis=0, mode="constant")

    delta = np.linalg.solve(
        pool(gram) + 0.03 * z.shape[1] * identity, pool(rhs - gram @ coef)
    )
    local = coef + delta
    rows = np.flatnonzero(visible.any(axis=1))
    last = rows[-1]
    if last < len(z) - 1:
        # Continue from the final observed strip. Variable complex amplitudes
        # carry less information about the phase far beyond the scan boundary.
        variation = np.mean(delta[rows, 1:, 0] ** 2, axis=0)
        power = coef[1:, 0] ** 2

        def pair_sum(a):
            return a.reshape(2, -1).sum(axis=0)

        instability = pair_sum(variation) / np.maximum(pair_sum(power), 1e-8)
        depth = np.arange(1, len(z) - last)[:, None]
        decay = np.exp(-depth * instability / (2 * sigma))
        edge = local[rows[-8:], 1:, 0].mean(axis=0)
        local[last + 1 :, 1:, 0] = edge * np.tile(decay, (1, 2))

    cosine, sine = coef[1:, 0].reshape(2, -1)
    phases = np.arctan2(-sine, cosine)  # A cos(2π f·r + phase)
    return (basis @ local)[..., 0], phases


def _residual(z, visible, lattice):
    """Shrink local residuals when adjacent differences suggest mostly noise."""
    residual = np.where(visible, z - lattice, 0.0)
    pairs = visible[:, 1:] & visible[:, :-1]
    if not pairs.any():
        return 0.0
    noise = np.mean(np.diff(residual, axis=1)[pairs] ** 2) / 2
    correlated = max(np.mean(residual[visible] ** 2) - noise, 1e-4)
    sigma = 1.6
    # 4πσ² approximates the effective sample size of a 2D Gaussian kernel.
    penalty = noise / (4 * np.pi * sigma**2 * correlated)
    mass = ndimage.gaussian_filter(visible.astype(float), sigma, mode="constant")
    total = ndimage.gaussian_filter(residual, sigma, mode="constant")
    return total / (mass + max(penalty, 1e-8))


def predict(x: Input) -> Prediction:
    """Fit one image, without sharing state, original masks or target values."""
    max_peaks = x.config.get("max_peaks", 12)
    sigma = x.config.get("phase_sigma", 4.0)
    if type(max_peaks) is not int or not 2 <= max_peaks <= 64:
        raise ValueError("max_peaks must be an integer between 2 and 64")
    if type(sigma) not in (int, float) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("phase_sigma must be a finite positive number")

    visible = ~x.mask
    observed = x.image[visible].astype(float)
    if not observed.size:
        raise ValueError("Fourier reconstruction requires visible measurements")
    center, scale = observed.mean(), observed.std()
    if not scale:
        return Prediction(
            np.full(x.image.shape, center), metadata={"fallback": "constant"}
        )

    z = np.zeros(x.image.shape)
    z[visible] = (observed - center) / scale
    frequencies, reason = _peaks(z, visible, max_peaks)
    metadata = {"fallback": reason}
    if reason:
        estimate = _smooth(z, visible)
    else:
        lattice, phases = _lattice(z, visible, frequencies, sigma)
        estimate = lattice + _residual(z, visible, lattice)
        metadata["frequency_yx"] = frequencies.tolist()
        metadata["phase_rad"] = phases.tolist()
    mean = np.clip(center + scale * estimate, observed.min(), observed.max())
    mean[visible] = observed
    return Prediction(mean, metadata=metadata)
