"""Test per-segment irregularity metrics."""

import numpy as np

from bm.irregularity import measure_segments
from bm.synthetic import make_bulge_membrane, make_membrane, make_y_membrane

PIXEL_SIZE_NM = 10.0


def _make_angled_band(angle_deg: float, h: int = 400, w: int = 500) -> np.ndarray:
    """Straight band at *angle_deg* from horizontal."""
    angle = np.radians(angle_deg)
    mask = np.zeros((h, w), dtype=np.uint8)
    xs = np.arange(w)
    cy = h / 2 + xs * np.tan(angle)
    ys = np.arange(h)[:, None]
    mask[(np.abs(ys - cy[None, :]) <= 3)] = 1
    return mask


def test_straight_band_waviness():
    for angle_deg in [0, 10, 22.5, 30, 45]:
        mask = _make_angled_band(angle_deg)
        segs = measure_segments(mask, pixel_size_nm=PIXEL_SIZE_NM)
        assert len(segs) > 0, f"No segments at {angle_deg} deg"
        for s in segs:
            assert abs(s["waviness"] - 1.0) <= 0.02, (
                f"Straight band at {angle_deg} deg: waviness "
                f"{s['waviness']:.4f} not within 0.02 of 1.0"
            )
            assert s["n_bulges"] == 0, (
                f"Expected 0 bulges at {angle_deg} deg, got {s['n_bulges']}"
            )


def test_wavy_band_higher_waviness():
    gentle_mask, _ = make_membrane([], pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gentle_segs = measure_segments(gentle_mask, PIXEL_SIZE_NM)
    gentle_max = max(s["waviness"] for s in gentle_segs)

    w, h = 500, 200
    xs = np.arange(w)
    centreline = h / 2 + 20 * np.sin(2 * np.pi * xs / 100)
    ys = np.arange(h)[:, None]
    wavy_mask = (np.abs(ys - centreline[None, :]) <= 3).astype(np.uint8)

    wavy_segs = measure_segments(wavy_mask, PIXEL_SIZE_NM)
    wavy_max = max(s["waviness"] for s in wavy_segs)

    assert wavy_max > gentle_max, (
        f"Strongly wavy max waviness {wavy_max:.4f} should exceed "
        f"gentle {gentle_max:.4f}"
    )


def test_bulge_detected():
    mask = make_bulge_membrane(pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    segs = measure_segments(mask, PIXEL_SIZE_NM)
    total_bulges = sum(s["n_bulges"] for s in segs)
    assert total_bulges == 1, f"Expected 1 bulge, found {total_bulges}"

    bulge_seg = [s for s in segs if s["n_bulges"] > 0][0]
    image_center_col = mask.shape[1] / 2
    assert abs(bulge_seg["center_col"] - image_center_col) < mask.shape[1] * 0.2, (
        f"Bulge at col {bulge_seg['center_col']:.0f}, "
        f"expected near {image_center_col:.0f}"
    )


def test_y_membrane_branch_point():
    mask, _ = make_y_membrane(gap_nm=None, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    segs = measure_segments(mask, PIXEL_SIZE_NM)
    total_bp = sum(s["n_branch_points"] for s in segs)
    assert total_bp == 1, (
        f"Expected 1 branch point in Y membrane, found {total_bp}"
    )


def test_width_matches_band():
    mask, _ = make_membrane([], pixel_size_nm=PIXEL_SIZE_NM, seed=0, thickness_nm=60)
    segs = measure_segments(mask, PIXEL_SIZE_NM)
    for s in segs:
        assert abs(s["mask_width_mean_nm"] - 60) <= 15, (
            f"Width {s['mask_width_mean_nm']:.1f} nm not within 15 nm of 60 nm"
        )


def test_every_branch_is_measured():
    """A cross of two straight 4 um bands has 8 um of membrane, whichever way the first walk turns."""
    mask = np.zeros((420, 420), dtype=np.uint8)
    mask[207:214, 10:410] = 1
    mask[10:410, 207:214] = 1
    total_nm = sum(s["length_nm"] for s in measure_segments(mask, PIXEL_SIZE_NM))
    assert 0.9 * 8000 <= total_nm <= 1.05 * 8000, total_nm
