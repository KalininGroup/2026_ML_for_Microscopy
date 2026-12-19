import numpy as np
import pytest

from mh3 import _stubs
from mh3.metrics import error_map, score_set

F, M, I = 0, 1, 255


def disc(shape, cy, cx, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r * r


def scene():
    """128x128 ferrite with one big and one small martensite region, and an ignored corner."""
    gt = np.zeros((128, 128), np.uint8)
    gt[disc(gt.shape, 40, 40, 20)] = M     # big, ~1250 px
    gt[disc(gt.shape, 100, 100, 5)] = M    # small, ~80 px
    gt[:6, :6] = I
    return gt


def test_old_keys_match_the_stub_exactly():
    """B0 was scored with the stub, so every key it had must keep its value."""
    rng = np.random.default_rng(0)
    gts = {str(i): rng.choice([F, M, I], (64, 64), p=[0.6, 0.35, 0.05]).astype(np.uint8) for i in range(5)}
    preds = {k: rng.choice([F, M], (64, 64)).astype(np.uint8) for k in gts}
    old, new = _stubs.score_set(preds, gts), score_set(preds, gts)
    for key, value in old.items():
        assert new[key] == pytest.approx(value, nan_ok=True) if key != "per_image" else new[key] == value, key


def test_perfect_prediction():
    gt = scene()
    s = score_set({"a": gt.copy()}, {"a": gt})
    assert s["iou_martensite"] == s["iou_ferrite"] == s["miou"] == 1.0
    assert s["precision_ferrite"] == s["recall_ferrite"] == 1.0
    assert s["frac_err_pp"] == s["frac_mae_pp"] == 0.0
    assert s["boundary_err_rate"] == s["interior_err_rate"] == 0.0
    assert (s["small_regions"], s["small_regions_missed"], s["false_regions"]) == (1, 0, 0)


def test_everything_wrong():
    gt = scene()
    pred = np.where(gt == M, F, M).astype(np.uint8)
    s = score_set({"a": pred}, {"a": gt})
    assert s["iou_martensite"] == s["iou_ferrite"] == 0.0
    assert s["small_regions_missed"] == 1


def test_ignored_pixels_change_nothing():
    gt = scene()
    pred = gt.copy()
    pred[:6, :6] = M  # wrong only where gt is 255
    assert score_set({"a": pred}, {"a": gt})["iou_martensite"] == 1.0


def test_missed_small_region_and_false_region():
    gt = scene()
    pred = gt.copy()
    pred[gt == I] = F
    pred[disc(gt.shape, 100, 100, 5)] = F   # miss the small region
    pred[disc(gt.shape, 100, 30, 6)] = M    # invent one in ferrite
    s = score_set({"a": pred}, {"a": gt})
    assert (s["small_regions"], s["small_regions_missed"], s["false_regions"]) == (1, 1, 1)


def test_boundary_errors_and_ferrite_fraction():
    gt = scene()
    pred = gt.copy()
    pred[gt == I] = F
    pred[disc(gt.shape, 40, 40, 21)] = M    # big region grown by 1 px: all errors on the boundary
    s = score_set({"a": pred}, {"a": gt})
    assert s["boundary_share_of_errors"] == 1.0 and s["interior_err_rate"] == 0.0
    assert s["frac_err_pp"] > 0  # too much martensite
    assert s["frac_err_pp_ferrite"] == -s["frac_err_pp"]
    assert s["recall_ferrite"] < 1.0 and s["precision_martensite"] < 1.0


def test_error_map_colours():
    gt = scene()
    pred = gt.copy()
    pred[disc(gt.shape, 100, 100, 5)] = F
    pred[64, 10] = M
    rgb = error_map(np.full(gt.shape, 128, np.uint8), pred, gt)
    assert tuple(rgb[100, 100]) == (255, 0, 0)   # missed martensite
    assert tuple(rgb[64, 10]) == (0, 0, 255)     # false martensite
    assert tuple(rgb[0, 0]) == (255, 255, 0)     # ignored
    assert tuple(rgb[64, 64]) == (128, 128, 128)
