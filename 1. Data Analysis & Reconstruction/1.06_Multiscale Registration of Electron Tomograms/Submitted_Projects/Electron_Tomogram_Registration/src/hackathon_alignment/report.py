"""Visual QA for an alignment: where the high-mag volume lands, and how well it matches."""

from __future__ import annotations

import typing

import numpy as np
from scipy.ndimage import affine_transform

from hackathon_alignment.align import bandpass, box_corners, standardize

if typing.TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import NDArray


def warp_low_to_high(low: NDArray, high_shape: tuple[int, ...], M: NDArray) -> NDArray[np.float32]:
    """Low-mag volume resampled onto the high-mag grid (NaN outside the low volume)."""
    return affine_transform(np.asarray(low, np.float32), M, output_shape=high_shape, order=1, cval=np.nan)


def plot_alignment(
    low: NDArray, high: NDArray, M: NDArray, path: str | PathLike[str], title: str = "", slab: int = 10
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    warped = warp_low_to_high(low, high.shape, M)
    zc = high.shape[0] // 2
    sl = slice(max(0, zc - slab // 2), zc + slab // 2)
    h = standardize(bandpass(np.asarray(high[sl], np.float32).sum(0), 1.0, 40.0))
    w = standardize(bandpass(np.nan_to_num(warped[sl]).sum(0), 1.0, 40.0))
    n = 8  # checkerboard tiles
    yy, xx = np.indices(h.shape)
    checker = np.where(((yy * n // h.shape[0]) + (xx * n // h.shape[1])) % 2 == 0, h, w)

    low2d = standardize(bandpass(np.asarray(low, np.float32).sum(0), 1.0, 10.0))
    corners = np.c_[box_corners(high.shape), np.ones(8)] @ M.T
    top = corners[[0, 1, 3, 2, 0], 1:3]  # z=0 face, in (y, x)

    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    ax[0].imshow(low2d, cmap="gray", vmin=-2.5, vmax=2.5)
    ax[0].plot(top[:, 1], top[:, 0], "r-")
    ax[0].set_title("low mag (z-projection) + high-mag footprint")
    for a, img, t in zip(ax[1:], (h, w, checker), ("high mag (central slab)", "low mag warped onto high grid", "checkerboard")):
        a.imshow(img, cmap="gray", vmin=-2.5, vmax=2.5)
        a.set_title(t)
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
