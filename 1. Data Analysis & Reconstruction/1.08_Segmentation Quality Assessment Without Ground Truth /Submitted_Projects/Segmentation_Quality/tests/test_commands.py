"""Checks of the newer commands (evaluate, validate, check) on small synthetic
data; no challenge data needed. Run: python tests/test_commands.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unlabeled.check import check_one  # noqa: E402
from unlabeled.files import check_volumes, find_volumes  # noqa: E402
from unlabeled.metrics import object_f1, spearman  # noqa: E402
from unlabeled.validation import aurc  # noqa: E402


def two_cubes():
    m = np.zeros((20, 20, 20), bool)
    m[2:6, 2:6, 2:6] = True
    m[12:16, 12:16, 12:16] = True
    return m


# ---- evaluate: object F1 ------------------------------------------
def test_object_f1_perfect_and_half():
    truth = two_cubes()
    assert object_f1(truth, truth) == 1.0
    half = truth.copy()
    half[12:16, 12:16, 12:16] = False          # one of two objects missing
    assert np.isclose(object_f1(half, truth), 2 * 1 / (1 + 2))


def test_object_f1_needs_iou_above_half():
    truth = two_cubes()
    shifted = np.roll(truth, 3, axis=0)        # overlap 1 of 4 slices: IoU < 0.5
    assert object_f1(shifted, truth) == 0.0
    assert np.isnan(object_f1(np.zeros_like(truth), np.zeros_like(truth)))


def test_spearman():
    assert np.isclose(spearman([1, 2, 3], [10, 20, 30]), 1.0)
    assert np.isclose(spearman([1, 2, 3], [30, 20, 10]), -1.0)


# ---- validate: risk-coverage -------------------------------------
def test_aurc_perfect_beats_reversed():
    dice = np.array([0.95, 0.9, 0.6, 0.3])
    perfect, reverse = aurc(dice, dice), aurc(dice, -dice)
    assert perfect < reverse
    assert np.isclose(aurc(np.ones(4), np.arange(4)), 0.0)   # no errors, no risk


# ---- steps 1-2: grouping files and checking sizes --------------------------
def make_dataset(root, sizes):
    """sizes: {candidate file name: shape}; image of ROI R001 is 8x8x8."""
    seg, img = root / "segmentations", root / "image"
    seg.mkdir(parents=True)
    img.mkdir()
    tifffile.imwrite(img / "R001.tif", np.zeros((8, 8, 8), np.uint8))
    for name, shape in sizes.items():
        tifffile.imwrite(seg / name, np.zeros(shape, np.uint8))


def test_find_and_check_volumes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_dataset(root, {"R001_pred_001.tif": (8, 8, 8), "R001_pred_002.tif": (8, 8, 4)})
        volumes = find_volumes(root, "R")
        assert list(volumes) == ["R001"]
        assert len(volumes["R001"]["candidates"]) == 2
        assert volumes["R001"]["image"] is not None and volumes["R001"]["gt"] is None
        problems = check_volumes(volumes)
        assert len(problems) == 1 and "R001_pred_002.tif" in problems[0]


# ---- check: final CSV check --------------------------------------
EXPECTED = {"a1.tif": "A", "a2.tif": "A", "b1.tif": "B", "b2.tif": "B"}


def run_check(files, per_roi=None):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pd.DataFrame({"file": files}).to_csv(tmp / "all.csv", index=False)
        folder = tmp / "per_roi"
        if per_roi:
            folder.mkdir()
            for roi, names in per_roi.items():
                pd.DataFrame({"file": names}).to_csv(folder / f"{roi}.csv", index=False)
        return check_one(tmp / "all.csv", EXPECTED, folder)


def test_check_passes_good_ranking():
    good = ["a2.tif", "a1.tif", "b1.tif", "b2.tif"]
    assert run_check(good) == []
    assert run_check(good, {"A": ["a2.tif", "a1.tif"], "B": ["b1.tif", "b2.tif"]}) == []


def test_check_finds_each_problem():
    assert any("more than once" in p for p in run_check(["a1.tif", "a1.tif", "b1.tif", "b2.tif"]))
    assert any("missing" in p for p in run_check(["a1.tif", "b1.tif", "b2.tif"]))
    assert any("not candidates" in p for p in run_check(list(EXPECTED) + ["x.tif"]))
    assert any("one block" in p for p in run_check(["a1.tif", "b1.tif", "a2.tif", "b2.tif"]))
    assert any("differs" in p for p in run_check(list(EXPECTED), {"A": ["a2.tif", "a1.tif"],
                                                                 "B": ["b1.tif", "b2.tif"]}))


# ---- maps: spatial maps of likely errors -----------------------------------
def ring_volume(broken=False, speck=False):
    z, y, x = np.mgrid[:6, :60, :60]
    r = np.hypot(y - 30, x - 30)
    m = (r > 10) & (r < 13)                    # a membrane ring in every slice
    if broken:
        m[:, 28:33, 40:46] = False             # cut the ring open
    if speck:
        m[2, 5, 5] = True                      # isolated one-voxel fragment
    return m


def test_maps_flags_open_rings_and_fragments():
    from unlabeled.maps import defect_layers
    open_ring, fragment, _ = defect_layers(ring_volume(), "CryoET")
    assert not open_ring.any() and not fragment.any()
    open_ring, fragment, _ = defect_layers(ring_volume(broken=True, speck=True), "CryoET")
    assert open_ring.sum() > 100 and fragment[2, 5, 5]


def test_map_lift_above_one_when_flags_hit_errors():
    from unlabeled.maps import defect_layers, test_candidate
    truth = np.repeat(ring_volume()[:1], 12, axis=0)   # 12 slices of a correct ring
    candidate = truth.copy()
    candidate[:, 2:14, 2:14] = True                    # plus a false thick blob
    result = test_candidate(candidate, truth, defect_layers(candidate, "CryoET"), "CryoET")
    assert result["lift"] > 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
