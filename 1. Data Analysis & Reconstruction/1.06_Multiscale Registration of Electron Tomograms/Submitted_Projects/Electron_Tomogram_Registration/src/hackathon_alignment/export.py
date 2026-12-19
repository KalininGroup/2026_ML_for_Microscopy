"""Write aligned 3D volumes (MRC) and transforms from alignment matrices.

M is the 4x4 "pull" matrix (z, y, x voxels) mapping a high-mag voxel to a low-mag voxel,
as produced by ``align_volumes`` / ``align_volumes_constrained``.

Outputs per high-mag tomogram:
* ``low_in_high_frame``: the low-mag volume resampled onto the high-mag grid (same shape and
  voxel size as the high-mag tomogram) -> open both side by side, voxel for voxel.
* ``high_in_low_frame``: the high-mag tomogram resampled to the low-mag voxel size, cropped to
  its footprint, with the MRC origin set so it overlays the low-mag volume in viewers that
  respect the origin (ChimeraX, IMOD 3dmod, napari-mrcfile).
And for the whole set:
* a mosaic: the low-mag volume with every aligned high-mag tomogram pasted in (intensities
  matched to the low-mag volume), plus a label volume (0 = none, i = i-th tomogram).
"""

from __future__ import annotations

import typing

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from hackathon_alignment.align import box_corners

if typing.TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

    from numpy.typing import NDArray


def write_mrc(path: str | PathLike[str], data: NDArray, voxel_size_A: float | Sequence[float],
              origin_A_xyz: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
    import mrcfile

    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(data))
        vs = np.broadcast_to(np.asarray(voxel_size_A, float), (3,))  # (z, y, x)
        m.voxel_size = (vs[2], vs[1], vs[0])
        m.header.origin = tuple(float(v) for v in origin_A_xyz)


def low_in_high_frame(low: NDArray, high_shape: Sequence[int], M: NDArray) -> NDArray[np.float32]:
    """Low-mag volume on the high-mag grid; outside the low volume filled with its mean."""
    low = np.asarray(low, np.float32)
    return affine_transform(low, M, output_shape=tuple(high_shape), order=1, cval=float(low.mean()))


def footprint_box(M: NDArray, high_shape: Sequence[int], low_shape: Sequence[int]) -> tuple[NDArray, NDArray]:
    """[start, stop) low-mag voxel box containing the high-mag volume, clipped to the low volume."""
    c = np.c_[box_corners(high_shape), np.ones(8)] @ M.T
    lo = np.maximum(np.floor(c[:, :3].min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(c[:, :3].max(0)).astype(int) + 1, np.asarray(low_shape))
    return lo, hi


def high_in_low_frame(high: NDArray, M: NDArray, low_shape: Sequence[int]) -> tuple[NDArray[np.float32], NDArray]:
    """High-mag volume resampled onto the low-mag grid inside its footprint box.

    Returns (crop, start): crop[q] = high at M^-1 (start + q); NaN outside the high volume.
    """
    lo, hi = footprint_box(M, high.shape, low_shape)
    Minv = np.linalg.inv(M)
    step = 1.0 / np.linalg.norm(M[:3, :3], axis=0)  # high voxels per low voxel, per axis
    blurred = gaussian_filter(np.asarray(high, np.float32), np.maximum((step - 1) / 2, 0))  # anti-alias
    crop = affine_transform(blurred, Minv[:3, :3], offset=Minv[:3, 3] + Minv[:3, :3] @ lo,
                            output_shape=tuple(hi - lo), order=1, cval=np.nan)
    return crop, lo


def physical_transform(M: NDArray, v_high_zyx: Sequence[float], v_low_zyx: Sequence[float]) -> dict[str, list]:
    """The same mapping in Angstrom (relative to each volume's first voxel), z,y,x and x,y,z order."""
    S_low, S_high_inv = np.diag([*v_low_zyx, 1.0]), np.diag([*(1 / np.asarray(v_high_zyx, float)), 1.0])
    P = S_low @ M @ S_high_inv  # high Angstrom (zyx) -> low Angstrom (zyx)
    J = np.eye(4)[[2, 1, 0, 3]]  # zyx <-> xyz
    return {"angstrom_zyx": P.tolist(), "angstrom_xyz": (J @ P @ J).tolist()}


class Mosaic:
    """Accumulates high-mag tomograms (on the low-mag grid) into the low-mag volume."""

    def __init__(self, low: NDArray):
        self.low = np.asarray(low, np.float32)
        self.sum = np.zeros(self.low.shape, np.float32)
        self.count = np.zeros(self.low.shape, np.uint8)
        self.labels = np.zeros(self.low.shape, np.uint8)

    def add(self, crop: NDArray, start: NDArray, label: int) -> None:
        sl = tuple(slice(int(s), int(s) + n) for s, n in zip(start, crop.shape))
        ok = np.isfinite(crop)
        ref = self.low[sl][ok]
        vals = crop[ok]
        vals = (vals - vals.mean()) / (vals.std() + 1e-12) * ref.std() + ref.mean()  # match intensities
        s, n, lab = self.sum[sl], self.count[sl], self.labels[sl]
        s[ok] += vals
        n[ok] += 1
        lab[ok] = label

    def result(self) -> NDArray[np.float32]:
        out = self.low.copy()
        m = self.count > 0
        out[m] = self.sum[m] / self.count[m]
        return out
