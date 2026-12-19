"""Non-local means on shared observations, with a visible-only shift search."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import correlate

from trustfill.api import Input, Prediction
from trustfill.reference import axes


def _shifts(z, visible, local_radius, search_radius, extra_shifts):
    """One of ±d per pair. Supplement a dense square with recurring offsets."""
    h, w = z.shape
    dy, dx = np.ogrid[1 - h : h, 1 - w : w]
    distance = np.maximum(abs(dy), abs(dx))
    half = (dy > 0) | ((dy == 0) & (dx > 0))
    origin = np.array([h - 1, w - 1])
    near = np.argwhere(half & (distance <= local_radius)) - origin
    if not extra_shifts or search_radius == local_radius:
        return near

    # Sum (a-b)^2 on jointly observed pairs at every lag. z is zero in
    # gaps, so the two squared terms must each be masked by the other side.
    mask = visible.astype(float)
    count = np.rint(correlate(mask, mask, method="fft"))
    squared = correlate(z * z, mask, method="fft")
    cross = correlate(z, z, method="fft")
    errors = squared + squared[::-1, ::-1] - 2 * cross
    candidates = np.nonzero(
        half
        & (distance > local_radius)
        & (distance <= search_radius)
        & (count >= 0.15 * visible.sum())
    )
    mse = errors[candidates] / count[candidates]
    best = np.argsort(mse, kind="stable")[:extra_shifts]
    far = np.column_stack(candidates)[best] - origin
    return np.vstack((near, far))


def _accumulate(z, visible, shifts, patch_size, min_overlap):
    """Accumulate each displacement in both directions without wrapping."""
    h, w = z.shape
    total = np.zeros_like(z)
    weights = np.zeros_like(z)
    eps = 1e-7  # squared units after standardization on the visible pixels

    def box(a):
        return uniform_filter(a, patch_size, mode="constant", output=np.float64)

    for dy, dx in shifts:
        a = np.s_[: h - dy, max(-dx, 0) : min(w - dx, w)]
        b = np.s_[dy:, max(dx, 0) : min(w + dx, w)]
        common = visible[a] & visible[b]
        mass = box(common)
        # Compare integer counts, including patches exactly at the threshold.
        enough = np.rint(mass * patch_size**2) >= min_overlap
        eligible = enough & (visible[a] ^ visible[b])
        if not eligible.any():
            continue

        diff = (z[a] - z[b]) * common
        squared = diff * diff
        global_mse = squared.sum() / common.sum()
        mass[~enough] = 1  # avoid division by zero outside admissible patches
        delta = box(diff) / mass
        # Halfway between raw and mean-centred patch MSE. Transfer half
        # the same local intensity offset to the observed source centre.
        local_mse = box(squared) / mass - 0.5 * delta**2
        weight = eligible / ((np.maximum(local_mse, 0) + eps) * (global_mse + eps) ** 3)
        for target, source, sign in ((a, b, 1), (b, a, -1)):
            contribution = weight * visible[source]
            total[target] += contribution * (z[source] + sign * 0.5 * delta)
            weights[target] += contribution
    return total, weights


def predict(x: Input) -> Prediction:
    """Estimate gaps in a single pass. No reconstructed value enters a patch."""
    size = x.config.get("patch_size", 13)
    minimum = x.config.get("min_overlap", 8)
    local = x.config.get("local_radius", 4)
    radius = x.config.get("search_radius", 48)
    extra = x.config.get("extra_shifts", 36)
    if not all(type(v) is int for v in (size, minimum, local, radius, extra)):
        raise ValueError("NLM parameters must be integers")
    if size < 3 or size % 2 == 0 or not 1 <= minimum < size**2:
        raise ValueError(
            "require odd patch_size >= 3 and 1 <= min_overlap < patch area"
        )
    if not 1 <= local <= radius or extra < 0:
        raise ValueError(
            "require 1 <= local_radius <= search_radius and extra_shifts >= 0"
        )

    visible = ~x.mask
    observed = x.image[visible].astype(np.float64)
    if not observed.size:
        raise ValueError("NLM requires visible measurements")
    centre, scale = observed.mean(), observed.std() or 1.0
    z = np.zeros_like(x.image, dtype=np.float64)
    z[visible] = (observed - centre) / scale
    shifts = _shifts(z, visible, local, radius, extra)
    total, weights = _accumulate(z, visible, shifts, size, minimum)
    matched = x.mask & (weights > 0)
    fallback = x.mask & ~matched
    mean = x.image.astype(np.float64)
    if fallback.any():
        mean[fallback] = axes(x).mean[fallback]
    mean[matched] = centre + scale * (total[matched] / weights[matched])
    return Prediction(
        mean,
        metadata={
            "patch_size": size,
            "min_overlap": minimum,
            "shift_pairs": len(shifts),
            "nlm_pixels": int(matched.sum()),
            "fallback_pixels": int(fallback.sum()),
            # The evaluator can intersect this with H without inferring the
            # path from equal predictions or disclosing the split to NLM.
            "fallback_packbits_hex": np.packbits(fallback).tobytes().hex(),
        },
    )
