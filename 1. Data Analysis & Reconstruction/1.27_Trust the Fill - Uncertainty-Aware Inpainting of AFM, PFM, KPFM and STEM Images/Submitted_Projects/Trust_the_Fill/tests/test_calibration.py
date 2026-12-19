import json

import numpy as np
import pytest

from trustfill.api import Input, Prediction
from trustfill.calibration import Calibrator


def _case(errors, *, visible=(0, 2), dataset="afm_height", mask_kind="blobs", raw=None):
    image = np.array([list(visible) + [np.nan] * len(errors)])
    mask = np.isnan(image)
    truth = np.array([list(visible) + list(errors)], dtype=np.float64)
    x = Input(image, mask, dataset, mask_kind, {}, 0)
    p = Prediction(
        np.where(mask, 0, image), std_raw=None if raw is None else np.array([raw])
    )
    holdout = mask & np.isfinite(truth)
    return x, p, truth, holdout


def test_constant_calibration_balances_replicates_images_and_mask_types():
    cal = Calibrator("constant")
    for image_id, errors, kind in [
        ("a", [2], "blobs"),
        ("a", [6] * 5, "blobs"),
        ("b", [2], "blobs"),
        ("a", [4], "cutoff"),
        ("b", [4], "cutoff"),
    ]:
        cal.update(*_case(errors, mask_kind=kind), image_id)
    for image_id in ("a", "b"):
        cal.update(*_case([8], dataset="stem"), image_id)

    x, p, _, _ = _case([100, 100], visible=(10, 20))
    np.testing.assert_allclose(
        cal.predict(x, p), [[0, 0, 10 * np.sqrt(3.5), 10 * np.sqrt(3.5)]]
    )

    unseen, p, _, _ = _case([100], visible=(10, 20), dataset="kpfm")
    assert cal.predict(unseen, p)[0, -1] == pytest.approx(10 * np.sqrt(9.75))
    state = cal.state()
    assert state["images"] == 4
    assert state["cases"] == 7
    assert json.loads(json.dumps(state, allow_nan=False)) == state


def test_distance_calibration_falls_back_when_only_one_image_supports_a_bin():
    cal = Calibrator("distance")
    full = _case([1, 3, 3, 7], visible=(0, 1))
    partial = _case([1, 3, 3, np.nan], visible=(0, 1))
    cal.update(*full, "a")
    cal.update(*full, "a")
    cal.update(*partial, "b")
    x, p, _, _ = _case([0] * 8, visible=(0, 1))
    assert (
        cal.state()["datasets"]["afm_height"]["masks"]["blobs"]["distance_bins"][2][
            "images"
        ]
        == 1
    )
    fallback = np.sqrt((17 + 19 / 3) / 2)
    np.testing.assert_allclose(cal.predict(x, p)[x.mask], [1, 3, 3] + [fallback] * 5)

    cal.update(*full, "b")
    assert cal.predict(x, p)[x.mask][3] == pytest.approx(7)


def test_scale_calibration_fits_global_rmse_of_standardized_errors():
    cal = Calibrator("scale")
    x, p, truth, holdout = _case([2, 6], raw=(np.nan, np.nan, 1, 2))
    cal.update(x, p, truth, holdout, "a")
    factor = np.sqrt((2**2 + 3**2) / 2)
    assert cal.state()["factor"] == pytest.approx(factor)
    np.testing.assert_allclose(cal.predict(x, p), [[0, 0, factor, 2 * factor]])
    np.testing.assert_array_equal(p.std_raw, [[np.nan, np.nan, 1, 2]])


@pytest.mark.parametrize("kind", ["constant", "distance", "scale"])
def test_perfect_prediction_on_flat_input_has_positive_float32_std(kind):
    cal = Calibrator(kind)
    x, p, truth, holdout = _case([0], visible=(10, 10), raw=(0, 0, 0))
    cal.update(x, p, truth, holdout, "a")
    sigma = cal.predict(x, p).astype(np.float32)
    assert np.isfinite(sigma[x.mask]).all()
    assert (sigma[x.mask] > 0).all()


def test_calibration_rejects_an_unfitted_prediction_or_a_leaking_holdout():
    cal = Calibrator("constant")
    x, p, truth, holdout = _case([0])
    with pytest.raises(ValueError, match="at least one fitted case"):
        cal.predict(x, p)
    holdout[0, 0] = True
    with pytest.raises(ValueError, match="subset of the input mask"):
        cal.update(x, p, truth, holdout, "a")
    assert cal.state()["cases"] == 0


@pytest.mark.parametrize("kind", ["constant", "mask", "distance"])
def test_one_calibration_group_uses_channel_not_global(kind):
    cal = Calibrator(kind)
    for i, err in enumerate([2, 4]):
        cal.update(
            *_case([err], dataset="kpfm", mask_kind=["blobs", "cutoff"][i]),
            str(i),
            "pair",
        )
    cal.update(*_case([200], dataset="stem"), "other")
    x, p, *_ = _case([0], dataset="kpfm")
    assert cal.predict(x, p)[0, -1] == pytest.approx(np.sqrt(10))
    assert "kpfm" in cal.state()["single_group_channels"]


def test_mask_calibration_is_constant_within_mask_and_restorable():
    cal = Calibrator("mask")
    for image in ["a", "b"]:
        cal.update(*_case([1, 3]), image)
        cal.update(*_case([10, 10], mask_kind="cutoff"), image)
    restored = Calibrator.from_state(json.loads(json.dumps(cal.state())))
    for kind, expected in [("blobs", np.sqrt(5)), ("cutoff", 10)]:
        x, p, *_ = _case([0] * 8, mask_kind=kind)
        np.testing.assert_allclose(restored.predict(x, p)[x.mask], expected)
