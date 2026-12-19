from __future__ import annotations

import typing
from pathlib import Path

import mdocfile
import numpy as np
from mrcfile.mrcmemmap import MrcMemmap

if typing.TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import NDArray

def get_mrc_stack(path: str | PathLike[str]) -> NDArray:
    with MrcMemmap(path) as mrc:
        if mrc.data is None:
            raise ValueError(f"{path} contains no data")
        return mrc.data


def get_middle_frames(path: str | PathLike[str], frame_count: int = 1) -> NDArray:
    with MrcMemmap(path) as mrc:
        if mrc.data is None:
            raise ValueError(f"{path} contains no data")
        stack_centre = int(np.floor(mrc.data.shape[0] / 2))
        start = stack_centre - int(np.floor(frame_count / 2))
        end = stack_centre + int(np.ceil(frame_count / 2))
        return mrc.data[start:end, :, :]


def get_volume_central_frames(volume: NDArray, frame_count: int = 10) -> NDArray:
    stack_centre = int(np.floor(volume.shape[0] / 2))
    start = stack_centre - int(np.floor(frame_count / 2))
    end = stack_centre + int(np.ceil(frame_count / 2))
    return volume[start:end, :, :]


def get_volume_central_thirds(
    volume: NDArray, frame_count: int = 10
) -> tuple[NDArray, NDArray, NDArray]:
    stack_centre = int(np.floor(volume.shape[0] / 2))
    start = stack_centre - int(np.floor(frame_count / 2))
    end = stack_centre + int(np.ceil(frame_count / 2))
    return (
        volume[start - frame_count - 1 : start, :, :],
        volume[start:end, :, :],
        volume[end : end + frame_count + 1, :, :],
    )


def get_voxel_size(path: str | PathLike[str]) -> tuple[float, float, float]:
    with MrcMemmap(path) as mrc:
        return mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z


def get_mdoc_info(path: str | PathLike[str]) -> dict[str, typing.Any]:
    path = Path(path)
    mdoc = mdocfile.read(path)
    idx = mdoc["TiltAngle"].abs().idxmin()
    d = mdoc.iloc[idx][  # type: ignore
        [
            "StagePosition",
            "ImageShift",
            "ImageSize",
            "PixelSpacing",
            "SpotSize",
            "ImageFile",
            "Magnification",
        ]
    ].to_dict()

    d["ZeroIndex"] = idx
    return d


def project_stack(stack: NDArray) -> NDArray:
    return np.sum(stack, axis=0)
