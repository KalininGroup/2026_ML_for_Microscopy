# Author: William W. Hyatt II

"""Test contact point predictions and state assignments."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from afm_contact import cnn_model, v2_models
from afm_contact import contact_model as tree
from afm_contact import inference as api


T = np.arange(tree.N_POINTS)
X = 710.0 - 2*T
Y = np.array([110, 145, 155])
F = np.abs(T - Y[:, None]) / 16


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Set up a small set of model weights for the tests."""
    folder = tmp_path_factory.mktemp("release")
    torch.manual_seed(87)
    torch.set_num_threads(2)
    spec = dict(v2_models.spec_for(6), width=12)
    v2_models.save([v2_models.build_model(spec).eval() for _ in range(3)],
                   folder/"pretrained.pt", spec)
    cnn_model.save(cnn_model.network().eval(), folder/"cnn.pt")
    target = (T >= Y[:, None]).astype(np.float32)
    tree.save(tree.train_model(tree.features(F), target, rounds=2), folder/"xgb.ubj")
    api.save_checksums(folder)
    return folder


@pytest.fixture
def stub(monkeypatch):
    """Use a fixed rule so we know which contact point to expect."""
    def decide(force, xgb, cnn, unets):
        """Move the XGBoost contact point forward by one sample."""
        assert xgb.shape == cnn.shape == force.shape
        assert unets.shape == (3, *force.shape)
        point = tree.decode(xgb)+1
        return dict(point=point+1, review=np.ones(len(point), bool), detail=point+2)
    monkeypatch.setitem(sys.modules, "afm_contact.adaptive_rule", SimpleNamespace(decide=decide))


@pytest.mark.parametrize("extra,method", [([], "xgb"), (["--method", "adaptive"], "adaptive")])
def test_csv_inference_reconstructs_selected_state(tmp_path, weights, stub, extra, method):
    """Check that state 1 lines up with the predicted contact point for each curve."""
    src, out, states = [tmp_path/f"{name}.csv" for name in ("curves", "out", "states")]
    frame = pd.DataFrame(dict(curve_id=np.repeat([11, 40, 61], len(T)),
                              pixel_index=np.repeat([301, 306, 400], len(T)),
                              state=-999, point_index=np.tile(T+1, 3),
                              x_nm=np.tile(X, 3), force_nN=F.ravel()))
    frame.iloc[::-1].to_csv(src, index=False)
    api.main([str(src), "--out", str(out), "--states", str(states), "--batch-size", "2",
              "--models", str(weights), *extra])
    points, labels = pd.read_csv(out), pd.read_csv(states)
    assert points.method.eq(method).all() and points.ensemble_review.all()
    np.testing.assert_array_equal(points.trace_id, [1, 2, 3])
    np.testing.assert_array_equal(points.curve_id, [11, 40, 61])
    np.testing.assert_array_equal(points.pixel_index, [301, 306, 400])
    np.testing.assert_array_equal(points.adaptive_point, points.xgb+1)
    np.testing.assert_array_equal(points.detail, points.xgb+2)
    np.testing.assert_array_equal(points.predicted_point, points.xgb+int(method == "adaptive"))
    np.testing.assert_array_equal(points.spread, np.ptp(points[["xgb","cnn","pretrained"]].values, 1))
    idx = points.predicted_point.to_numpy()-1
    np.testing.assert_allclose(points.predicted_x_nm, X[idx])
    np.testing.assert_allclose(points.predicted_force_nN, F[np.arange(3),idx])
    np.testing.assert_array_equal(labels.state.values.reshape(F.shape), np.sign(T-idx[:,None])+1)
    np.testing.assert_array_equal(labels[labels.state==1].point_index, idx+1)
    np.testing.assert_array_equal(labels[labels.state==1].curve_id, points.curve_id)


@pytest.mark.parametrize("axis", [None, X, np.stack([X, X+1, X+2])])
def test_npy_shape_and_optional_coordinates(tmp_path, weights, stub, axis):
    """Test NumPy force curves with and without displacement data."""
    src, out, coord = tmp_path/"force.npy", tmp_path/"out.csv", tmp_path/"axis.npy"
    values = F if axis is not None else F[0]
    np.save(src, values.astype(np.float32))
    opts = []
    if axis is not None:
        np.save(coord, axis)
        opts = ["--x-nm", str(coord)]
    api.main([str(src), "--out", str(out), "--models", str(weights), "--batch-size", "1", *opts])
    table = pd.read_csv(out)
    if axis is None:
        assert len(table) == 1 and table.predicted_x_nm.isna().all()
    else:
        idx = np.arange(3), table.predicted_point.to_numpy()-1
        np.testing.assert_allclose(table.predicted_x_nm, np.broadcast_to(axis, F.shape)[idx])


def test_preserve_input_and_reject_late_flat_curve(tmp_path, weights, stub):
    """Check that a flat curve stops the run without changing the input or leaving partial files."""
    src, out, states = tmp_path/"bad.npy", tmp_path/"out.csv", tmp_path/"states.csv"
    np.save(src, np.vstack([F, np.ones(len(T))]))
    before = src.read_bytes()
    for dest, state in [(src, states), (out, src), (out, out), (out, states)]:
        with pytest.raises(SystemExit):
            api.main([str(src), "--out", str(dest), "--states", str(state),
                      "--models", str(weights), "--batch-size", "3"])
        assert not out.exists() and not states.exists() and src.read_bytes() == before


def test_invalid_arrays(tmp_path):
    """Check that the reader rejects invalid force and displacement arrays."""
    src, coord = tmp_path/"bad.npy", tmp_path/"axis.npy"
    for array in (F.astype(np.int16), F[:, :-1], F.T):
        np.save(src, array)
        with pytest.raises(ValueError):
            list(api.batches(src, None, 2))
    np.save(src, F)
    for x in (X[::-1], X*np.nan, np.stack([X, X])):
        np.save(coord, x)
        with pytest.raises(ValueError):
            list(api.batches(src, coord, 2))


def test_real_rule_decodes_and_is_independent_of_batch_size(weights):
    """Compare predictions for individual curves and the same curves in a batch."""
    predict = api.predictor(weights, method="adaptive")
    whole = predict(F)
    split = pd.concat([predict(f[None]) for f in F], ignore_index=True)
    for name in ("predicted_point", "adaptive_point", "review", "xgb", "cnn", "pretrained"):
        np.testing.assert_array_equal(whole[name], split[name])
    np.testing.assert_array_equal(whole.predicted_point, whole.adaptive_point)
