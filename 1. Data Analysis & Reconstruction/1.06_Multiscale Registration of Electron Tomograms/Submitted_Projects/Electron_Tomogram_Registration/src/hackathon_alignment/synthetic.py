"""Synthetic low/high-mag pairs with a known transform, for testing the alignment."""

from __future__ import annotations

import typing

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from hackathon_alignment.align import homogeneous, rotation_zyx

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def make_synthetic_pair(
    seed: int = 0,
    low_shape: Sequence[int] = (48, 160, 160),
    high_shape: Sequence[int] = (72, 256, 256),
    scale: float = 0.275,
    angle_deg: float = 37.0,
    tilt_deg: tuple[float, float] = (1.5, -1.0),
    center_low: Sequence[float] = (24.0, 70.0, 85.0),
    flip: tuple[int, int, int] = (1, 1, 1),
    noise_low: float = 0.3,
    noise_high: float = 0.5,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float64]]:
    """Returns (low, high, true 4x4 matrix high voxel -> low voxel).

    The specimen is a smooth random field on the low grid. The high-mag volume views a
    rotated, tilted, `scale`-times-finer patch of it, with extra fine detail and noise
    that the low-mag volume cannot see.
    """
    rng = np.random.default_rng(seed)
    specimen = gaussian_filter(rng.standard_normal(low_shape), 1.2)
    specimen /= specimen.std()

    A = scale * rotation_zyx(angle_deg, *tilt_deg) @ np.diag(np.asarray(flip, float))
    c_high = (np.asarray(high_shape, float) - 1) / 2
    M = homogeneous(A, np.asarray(center_low, float) - A @ c_high)

    high = affine_transform(specimen, A, offset=M[:3, 3], output_shape=tuple(high_shape), order=3, mode="nearest")
    high += 0.3 * gaussian_filter(rng.standard_normal(high_shape), 1.0) / 0.2  # fine detail
    high += noise_high * rng.standard_normal(high_shape)

    low = specimen + noise_low * rng.standard_normal(low_shape)
    return low.astype(np.float32), high.astype(np.float32), M
