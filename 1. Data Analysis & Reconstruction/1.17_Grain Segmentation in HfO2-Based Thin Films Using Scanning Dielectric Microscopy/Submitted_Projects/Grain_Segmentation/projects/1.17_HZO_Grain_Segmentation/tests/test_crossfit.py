from pathlib import Path

import pytest

from src.evaluation import crossfit as C


def test_three_folds_match_approved_table():
    f = C.folds()
    assert [x.held_out_positions for x in f] == [("Position 1",), ("Position 2",), ("Position 3",)]
    assert [x.development_positions for x in f] == [("Position 2", "Position 3"), ("Position 1", "Position 3"), ("Position 1", "Position 2")]


def test_no_overlap_each_field_held_out_once_all_materials():
    f = C.folds()
    allf = {(m, p) for m in C.MATERIALS for p in C.POSITIONS}
    held_all = [h for x in f for h in x.held_out]
    assert sorted(held_all) == sorted(allf) and len(held_all) == 9
    for x in f:
        assert len(x.held_out) == 3 and len(x.development) == 6
        assert not set(x.held_out) & set(x.development)
        assert set(x.held_out) | set(x.development) == allf
        assert {m for m, _ in x.held_out} == set(C.MATERIALS)


def test_leakage_detected_for_any_file_of_a_held_out_field():
    data = Path("/d")
    fold1 = C.folds()[0]
    ok = [data / "HZO/Position 2/SDM/a_Forward_x.tiff", data / "ZrO2/Position 3/PFM/b_Backward_y.tiff"]
    C.assert_no_leakage(fold1, ok)
    for f in ("Forward", "Backward"):
        with pytest.raises(C.LeakageError):
            C.assert_no_leakage(fold1, ok + [data / f"HfO2/Position 1/PFM/c_{f}_z.tiff"])
    assert C.development_paths(fold1, ok + [data / "HfO2/Position 1/SDM/q.tiff"]) == ok


def test_field_of_rejects_unknown_layout():
    with pytest.raises(ValueError):
        C.field_of("/tmp/random.tiff")
