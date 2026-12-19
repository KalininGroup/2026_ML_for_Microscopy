"""Noise-aware, stage-constrained subpixel registration.

Coordinates follow the public baseline: ``dx`` is a positive image shift to the
right and ``dy`` is a positive image shift downward.  The logged stage position
is converted from nm to pixels and used as the alignment-shift prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndi_shift
from scipy.optimize import minimize


def anscombe(counts: np.ndarray) -> np.ndarray:
    """Variance-stabilizing transform for Poisson counts."""
    return 2.0 * np.sqrt(np.clip(np.asarray(counts, dtype=float), 0.0, None) + 3.0 / 8.0)


def mean_normalize(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=float)
    return frames / np.maximum(frames.mean(axis=(-2, -1), keepdims=True), 1e-12)


def shift_with_valid_mask(
    image: np.ndarray, dx: float, dy: float, order: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Translate an image without wraparound and return the interpolated valid mask."""
    shifted = ndi_shift(
        np.asarray(image, dtype=float),
        shift=(dy, dx),
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=order > 1,
    )
    valid = ndi_shift(
        np.ones_like(image, dtype=float),
        shift=(dy, dx),
        order=0,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ) > 0.5
    return shifted, valid


def overlap_ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """Pearson correlation over finite valid overlap, with robust clipping."""
    mask = valid & np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 0.55 * a.size:
        return -1.0
    av = a[mask]
    bv = b[mask]
    alo, ahi = np.quantile(av, [0.01, 0.99])
    blo, bhi = np.quantile(bv, [0.01, 0.99])
    av = np.clip(av, alo, ahi)
    bv = np.clip(bv, blo, bhi)
    av = av - av.mean()
    bv = bv - bv.mean()
    den = np.linalg.norm(av) * np.linalg.norm(bv)
    return float(np.dot(av, bv) / den) if den > 0 else -1.0


@dataclass(frozen=True)
class RegistrationResult:
    dx: float
    dy: float
    expected_dx: float
    expected_dy: float
    residual_dx: float
    residual_dy: float
    score: float
    stage_only_score: float
    confidence_gap: float
    search_radius_px: float
    overlap_fraction: float


def _filtered_channels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = anscombe(image)
    low = gaussian_filter(image, 2.0, mode="reflect")
    high = image - gaussian_filter(image, 0.8, mode="reflect")
    return low, high


def register_pair_stage_constrained(
    reference: np.ndarray,
    moving: np.ndarray,
    expected_dx: float,
    expected_dy: float,
    stage_sigma_px: float,
    calibration_fraction: float = 0.02,
    max_radius_px: float = 2.5,
    grid_step_px: float = 0.5,
) -> RegistrationResult:
    """Refine a logged stage shift using overlap-only multiscale correlation.

    The search radius combines three standard deviations of stage-readout error,
    a 2% pixel-size calibration allowance, and a 0.35 px interpolation floor.
    A weak quadratic prior favors the logged shift when periodic peaks tie.
    """
    ref_low, ref_high = _filtered_channels(reference)
    mov_low, mov_high = _filtered_channels(moving)
    expected_mag = float(np.hypot(expected_dx, expected_dy))
    radius = min(
        max_radius_px,
        max(0.6, 3.0 * stage_sigma_px + calibration_fraction * expected_mag + 0.35),
    )

    def objective(residual: np.ndarray, include_prior: bool = True) -> float:
        dx = expected_dx + float(residual[0])
        dy = expected_dy + float(residual[1])
        shifted_low, valid = shift_with_valid_mask(mov_low, dx, dy, order=3)
        shifted_high, _ = shift_with_valid_mask(mov_high, dx, dy, order=3)
        score = 0.45 * overlap_ncc(ref_low, shifted_low, valid)
        score += 0.55 * overlap_ncc(ref_high, shifted_high, valid)
        if include_prior:
            score -= 0.015 * float(np.dot(residual, residual)) / max(radius**2, 1e-9)
        return score

    stage_score = objective(np.zeros(2), include_prior=False)
    values = np.arange(-radius, radius + grid_step_px * 0.5, grid_step_px)
    candidates: list[tuple[float, float, float]] = []
    for ry in values:
        for rx in values:
            if rx * rx + ry * ry <= radius * radius * 1.05:
                candidates.append((objective(np.array([rx, ry])), rx, ry))
    candidates.sort(reverse=True)
    seed = np.clip(np.array([candidates[0][1], candidates[0][2]]), -radius, radius)
    optimized = minimize(
        lambda r: -objective(r),
        seed,
        method="Powell",
        bounds=[(-radius, radius), (-radius, radius)],
        options={"xtol": 0.01, "ftol": 1e-5, "maxiter": 40},
    )
    residual = np.asarray(optimized.x, dtype=float)
    if np.linalg.norm(residual) > radius:
        residual *= radius / np.linalg.norm(residual)
    best_score = objective(residual)
    separated = [
        score
        for score, rx, ry in candidates
        if np.hypot(rx - residual[0], ry - residual[1]) >= 0.6
    ]
    second_score = max(separated) if separated else candidates[-1][0]
    dx = expected_dx + float(residual[0])
    dy = expected_dy + float(residual[1])
    _, valid = shift_with_valid_mask(moving, dx, dy, order=1)
    return RegistrationResult(
        dx=dx,
        dy=dy,
        expected_dx=float(expected_dx),
        expected_dy=float(expected_dy),
        residual_dx=float(residual[0]),
        residual_dy=float(residual[1]),
        score=float(best_score),
        stage_only_score=float(stage_score),
        confidence_gap=float(max(best_score - second_score, 0.0)),
        search_radius_px=float(radius),
        overlap_fraction=float(valid.mean()),
    )


@dataclass
class RegisteredSeries:
    raw: np.ndarray
    normalized: np.ndarray
    stabilized: np.ndarray
    aligned_raw: np.ndarray
    aligned_normalized: np.ndarray
    aligned_stabilized: np.ndarray
    valid_masks: np.ndarray
    shifts_px: np.ndarray
    expected_shifts_px: np.ndarray
    pair_results: list[RegistrationResult]


def register_series(
    frames: np.ndarray,
    stage_nm: np.ndarray,
    pixel_a: float,
    stage_readout_sigma_nm: float = 0.02,
) -> RegisteredSeries:
    """Register every frame to frame 1 using the logged stage displacement prior."""
    raw = np.asarray(frames, dtype=float)
    normalized = mean_normalize(raw)
    stabilized = anscombe(raw)
    stage_px = np.asarray(stage_nm, dtype=float) * 10.0 / float(pixel_a)
    expected = stage_px - stage_px[0]
    sigma_px = stage_readout_sigma_nm * 10.0 / float(pixel_a)
    results: list[RegistrationResult] = []
    shifts = np.zeros_like(expected)
    for index in range(1, len(raw)):
        result = register_pair_stage_constrained(
            raw[0], raw[index], expected[index, 0], expected[index, 1], sigma_px
        )
        results.append(result)
        shifts[index] = [result.dx, result.dy]

    def align(stack: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
        aligned = []
        masks = []
        for frame, (dx, dy) in zip(stack, shifts):
            shifted, valid = shift_with_valid_mask(frame, dx, dy, order=order)
            aligned.append(shifted)
            masks.append(valid)
        return np.stack(aligned), np.stack(masks)

    aligned_raw, masks = align(raw, 3)
    aligned_normalized, _ = align(normalized, 3)
    aligned_stabilized, _ = align(stabilized, 3)
    return RegisteredSeries(
        raw=raw,
        normalized=normalized,
        stabilized=stabilized,
        aligned_raw=aligned_raw,
        aligned_normalized=aligned_normalized,
        aligned_stabilized=aligned_stabilized,
        valid_masks=masks,
        shifts_px=shifts,
        expected_shifts_px=expected,
        pair_results=results,
    )


def common_valid_mask(valid_masks: np.ndarray) -> np.ndarray:
    return np.logical_and.reduce(np.asarray(valid_masks, dtype=bool), axis=0)

