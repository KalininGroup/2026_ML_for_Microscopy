"""Test gap detection against synthetic membranes with known gaps."""

from bm.continuity import find_gaps
from bm.synthetic import (
    make_bulge_membrane,
    make_membrane,
    make_parallel_membranes,
    make_y_membrane,
)

PIXEL_SIZE_NM = 10.0
TRUE_GAPS_NM = [100.0, 300.0, 600.0]
TOLERANCE_NM = 30.0


def test_finds_correct_number_of_gaps():
    mask, _ = make_membrane(TRUE_GAPS_NM, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == len(TRUE_GAPS_NM), (
        f"Expected {len(TRUE_GAPS_NM)} gaps, found {len(gaps)}"
    )


def test_gap_lengths_within_tolerance():
    mask, _ = make_membrane(TRUE_GAPS_NM, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    detected = sorted(g["length_nm"] for g in gaps)
    expected = sorted(TRUE_GAPS_NM)
    for det, exp in zip(detected, expected):
        assert abs(det - exp) <= TOLERANCE_NM, (
            f"Gap length {det:.1f} nm not within {TOLERANCE_NM} nm of expected {exp:.1f} nm"
        )


def test_no_gaps_in_continuous_membrane():
    mask, _ = make_membrane([], pixel_size_nm=PIXEL_SIZE_NM, seed=42)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == 0, f"Expected 0 gaps, found {len(gaps)}"


def test_parallel_membranes_no_cross_pairing():
    gaps_top = [200.0, 500.0]
    gaps_bottom = [300.0]
    all_true = sorted(gaps_top + gaps_bottom)

    mask, _, _ = make_parallel_membranes(
        gaps_top, gaps_bottom,
        separation_nm=1000.0, pixel_size_nm=PIXEL_SIZE_NM, seed=7,
    )
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)

    assert len(gaps) == 3, (
        f"Expected 3 gaps (2 top + 1 bottom), found {len(gaps)}: "
        f"{[g['length_nm'] for g in gaps]}"
    )

    detected = sorted(g["length_nm"] for g in gaps)
    for det, exp in zip(detected, all_true):
        assert abs(det - exp) <= TOLERANCE_NM, (
            f"Gap {det:.1f} nm not within {TOLERANCE_NM} nm of {exp:.1f} nm"
        )


def test_bulge_no_false_gaps():
    mask = make_bulge_membrane(pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == 0, (
        f"Expected 0 gaps in bulge membrane, found {len(gaps)}: "
        f"{[g['length_nm'] for g in gaps]}"
    )


def test_y_membrane_no_false_gaps():
    mask, _ = make_y_membrane(gap_nm=None, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == 0, (
        f"Expected 0 gaps in Y membrane, found {len(gaps)}: "
        f"{[g['length_nm'] for g in gaps]}"
    )


def test_y_membrane_with_gap():
    true_gap = 300.0
    mask, _ = make_y_membrane(gap_nm=true_gap, pixel_size_nm=PIXEL_SIZE_NM, seed=0)
    gaps = find_gaps(mask, pixel_size_nm=PIXEL_SIZE_NM)
    assert len(gaps) == 1, (
        f"Expected 1 gap in Y membrane, found {len(gaps)}: "
        f"{[g['length_nm'] for g in gaps]}"
    )
    assert abs(gaps[0]["length_nm"] - true_gap) <= TOLERANCE_NM, (
        f"Gap {gaps[0]['length_nm']:.1f} nm not within {TOLERANCE_NM} nm "
        f"of {true_gap} nm"
    )
