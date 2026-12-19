import numpy as np
from scipy import ndimage as ndi

from src.segmentation.joint_channels import preprocess, segment_pair, translation_scores


def test_translation_scores_find_the_shift_applied_to_aux5() -> None:
    fixed = np.random.default_rng(42).integers(0, 256, (40, 40), dtype=np.uint8)
    moving = ndi.shift(fixed, (2, -3), order=0, mode="nearest")
    scores = translation_scores(fixed, moving, radius=4)
    for metric in ("absolute_rank_correlation", "gradient_correlation"):
        best = max(
            (row for row in scores if row["tile"] == "whole_interior" and row["metric"] == metric),
            key=lambda row: row["score"],
        )
        assert (best["dy"], best["dx"]) == (-2, 3)


def test_joint_candidates_handle_empty_support_and_agree_for_identical_edges() -> None:
    raw = np.zeros((40, 40), dtype=np.uint8)
    raw[12:28, 12:28] = 200
    settings = dict(method="adaptive", block_size=15, opening_radius=1, closing_radius=1, min_area=4)
    zero = preprocess(np.zeros_like(raw), 1, 0)
    empty = segment_pair(zero, zero, settings, 5)
    assert all(not image.any() for image in empty.values())
    image = preprocess(raw, 0, 0.75)
    same = segment_pair(image, image, settings, 5)
    assert same["consensus"].any()
    assert np.array_equal(same["equal_edge"], same["amplitude_gated_edge"])
