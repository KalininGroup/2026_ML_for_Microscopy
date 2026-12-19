from __future__ import annotations

import typing

import numpy as np
from scipy.ndimage import affine_transform
from skimage.exposure import equalize_adapthist
from skimage.metrics import structural_similarity

from hackathon_alignment.utils import (
    get_mrc_stack,
    get_volume_central_frames,
    get_volume_central_thirds,
    project_stack,
)

if typing.TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import NDArray

    AffineMatrix3D = (
        tuple[
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
        ]
        | NDArray[np.float64]
    )


def compare_structural_similarity_2d(
    image: NDArray[np.floating | np.integer],
    target: NDArray[np.floating | np.integer],
) -> float:
    image -= image.min()
    image /= image.max()
    image = equalize_adapthist(image)

    target -= target.min()
    target /= target.max()
    target = equalize_adapthist(target)

    if len(image.shape) == 3:
        proj = project_stack(image)
    elif len(image.shape) == 2:
        proj = image
    else:
        raise ValueError("Image is not 3D or 2D")

    if len(target.shape) == 3:
        target_proj = project_stack(target)
    elif len(target.shape) == 2:
        target_proj = target
    else:
        raise ValueError("Target is not 3D or 2D")

    return structural_similarity(
        proj,
        target_proj,
        data_range=max(proj.max(), target_proj.max())
        - min(proj.min(), target_proj.min()),
        gradient=False,
        full=False,
    )


def compare_structural_similarity_3d(
    image_stacks: tuple[
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
    ],
    target_stacks: tuple[
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
    ],
) -> float:

    return (
        sum(
            (
                compare_structural_similarity_2d(image_stacks[0], target_stacks[0]),
                compare_structural_similarity_2d(image_stacks[1], target_stacks[1]),
                compare_structural_similarity_2d(image_stacks[2], target_stacks[2]),
            )
        )
        / 3
    )


def compare_difference_2d(
    image: NDArray[np.floating | np.integer],
    target: NDArray[np.floating | np.integer],
) -> float:
    proj = np.nansum(equalize_adapthist(image), axis=0)
    target_proj = np.nansum(equalize_adapthist(target), axis=0)
    return np.sum(np.abs(proj - target_proj))


def compare_difference_3d(
    image_stacks: tuple[
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
    ],
    target_stacks: tuple[
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
        NDArray[np.floating | np.integer],
    ],
) -> float:

    return (
        sum(
            (
                compare_difference_2d(image_stacks[0], target_stacks[0]),
                compare_difference_2d(image_stacks[1], target_stacks[1]),
                compare_difference_2d(image_stacks[2], target_stacks[2]),
            )
        )
        / 3
    )

def check_correlations_3d(
    lower_mag_volume: NDArray,
    *higher_mag_volumes_and_transforms: tuple[NDArray, AffineMatrix3D],
) -> tuple[float, float]:

    frame_count = 10

    ss_score = 0.0
    diff_score = 0.0
    count = 0

    for higher_mag_volume, transform_matrix in higher_mag_volumes_and_transforms:
        # No need to convert from 'push' to a 'pull' matrix as we're transforming the lower mag to the higher mag, which is the inverse move.
        warped_lower_mag_volume = affine_transform(
            lower_mag_volume,
            transform_matrix,
            output_shape=higher_mag_volume.shape,
        )

        # Crop
        higher_mag_shape = higher_mag_volume.shape
        warped_lower_mag_volume = warped_lower_mag_volume[
            : higher_mag_shape[0], : higher_mag_shape[1], : higher_mag_shape[2]
        ]

        # Compare
        higher_mag_central_thirds = get_volume_central_thirds(
            higher_mag_volume, frame_count=frame_count
        )
        lower_mag_central_thirds = get_volume_central_thirds(
            warped_lower_mag_volume, frame_count=frame_count
        )
        current_ss_score = compare_structural_similarity_3d(
            higher_mag_central_thirds,
            lower_mag_central_thirds,
        )

        ss_score += current_ss_score

        current_diff_score = compare_difference_3d(
            higher_mag_central_thirds, lower_mag_central_thirds
        )
        diff_score += current_diff_score

        count += 1

    return ss_score / count, diff_score / count


def check_correlations_2d(
    lower_mag_frame: NDArray,
    *higher_mag_volumes_and_transforms: tuple[NDArray, AffineMatrix3D],
) -> tuple[float, float]:

    frame_count = 10

    ss_score = 0.0
    diff_score = 0.0
    count = 0

    for higher_mag_volume, transform_matrix in higher_mag_volumes_and_transforms:
        higher_mag_shape = higher_mag_volume.shape[1:]

        # No need to convert from 'push' to a 'pull' matrix as we're transforming the lower mag to the higher mag, which is the inverse move.
        warped_lower_mag_frame = affine_transform(
            lower_mag_frame,
            transform_matrix,
            output_shape=higher_mag_shape,
        )

        # Crop
        warped_lower_mag_frame = warped_lower_mag_frame[
            : higher_mag_shape[0], : higher_mag_shape[1]
        ]

        # Compare
        higher_mag_centre = np.sum(get_volume_central_frames(
            higher_mag_volume, frame_count=frame_count
        ), axis=0)

        current_ss_score = compare_structural_similarity_2d(
            higher_mag_centre,
            warped_lower_mag_frame,
        )

        ss_score += current_ss_score

        current_diff_score = compare_difference_2d(
            higher_mag_centre, warped_lower_mag_frame
        )
        diff_score += current_diff_score

        count += 1

    return ss_score / count, diff_score / count


def check_correlations_3d_paths(
    lower_mag_path: str | PathLike[str],
    *higher_mag_paths_and_transforms: tuple[str | PathLike[str], AffineMatrix3D],
) -> None:

    ss_score = 0.0
    diff_score = 0.0
    count = 0

    lower_mag_volume = get_mrc_stack(lower_mag_path)
    for higher_mag_path, transform_matrix in higher_mag_paths_and_transforms:
        higher_mag_volume = get_mrc_stack(higher_mag_path)

        current_ss_score, current_diff_score = check_correlations_3d(
            lower_mag_volume, (higher_mag_volume, transform_matrix)
        )

        print(f"Structural similarity score for {higher_mag_path}: {current_ss_score}")
        ss_score += current_ss_score

        print(f"Difference score for {higher_mag_path}: {current_diff_score}")
        diff_score += current_diff_score

        count += 1

    print(f"Average structural similarity score: {ss_score / count}")
    print(f"Average difference score: {diff_score / count}")
