# Author: William W. Hyatt II

"""Compare training with and without raw retraction curves."""

import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from training import pretrain as raw
from afm_contact import rescnn, v2_models


@pytest.fixture(autouse=True)
def single_thread():
    """Run each test on one CPU thread."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def data():
    """Generate five force curves with two contact annotations per curve."""
    point = np.arange(306)
    cp = 105 + np.arange(5)[:, None]
    force = (np.abs(point-cp)/12 + np.sin(point/13)).astype(np.float32)
    target = .5*(point >= cp) + .5*(point >= cp+2)
    return force, target.astype(np.float32)


def test_invisible_target_values_and_visible_anchors():
    """Check that changing the masked force values leaves the model input unchanged."""
    x = torch.from_numpy(data()[0])
    torch.manual_seed(40)
    filled, residual, hidden = raw._masked(x)
    blocks = hidden.reshape(-1, 51)
    assert not blocks[:, [0, -1]].any()
    assert (blocks[:, 1:] != blocks[:, :-1]).sum(1).eq(2).all()
    assert blocks.sum(1).min() >= 8 and blocks.sum(1).max() <= 24
    torch.testing.assert_close(x, filled+.1*residual.sinh())
    assert torch.equal(x[~hidden], filled[~hidden])
    torch.manual_seed(40)
    other, y, mask = raw._masked(x + hidden*42)
    assert torch.equal(mask, hidden) and torch.equal(filled, other)
    assert not torch.equal(y, residual)


def test_new_head_with_same_seed_and_unchanged_supervised_random_stream():
    """Check that both models start fine-tuning with the same prediction head and random sequence."""
    x, _ = data()
    cfg = raw.spec(2)
    assert json.loads(json.dumps(cfg)) == cfg
    fresh = raw._initialize(cfg, None, "cpu", 19, 0, None)
    expected = torch.rand(20)
    trained = raw._initialize(cfg, iter([x]), "cpu", 19, 1, lambda *args: None)
    assert torch.equal(expected, torch.rand(20))
    for key, tensor in fresh.head.state_dict().items():
        assert torch.equal(tensor, trained.head.state_dict()[key])
    assert not torch.equal(fresh.branches[0].weight, trained.branches[0].weight)
    assert all(m.num_batches_tracked.item() == 0 for m in trained.modules()
               if isinstance(m, torch.nn.BatchNorm1d))


def test_control_matches_original_gen2_fit_without_reading_raw_data():
    """Compare training from scratch with the original U-Net training run."""
    x, y = data()
    def forbidden():
        """Fail the test if training from scratch uses any raw curves."""
        raise AssertionError("Used pretraining data in scratch arm")
        yield
    expected = v2_models.fit(x, y, spec=raw.spec(2), seed=9, device="cpu")
    history = []
    trained = raw.train(x, y, forbidden(), device="cpu", seed=9,
                        ssl_steps=0, finetune_epochs=2, history=history)
    for name, value in expected.state_dict().items():
        assert torch.equal(value, trained.state_dict()[name])
    assert [r["stage"] for r in history] == ["finetune", "finetune"]


def test_pretrain_finetune_repeatability_and_round_trip(tmp_path):
    """Check that training is repeatable and reloading the model preserves its predictions."""
    x, y = data()
    args = dict(device="cpu", seed=7, ssl_steps=2, finetune_epochs=2)
    history = []
    gen = iter([x, x+1, "unconsumed"])
    model = raw.train(x, y, gen, history=history, **args)
    assert not model.training and next(gen) == "unconsumed"
    assert [(e["stage"], e["step"]) for e in history] == [
        ("pretrain", 2), ("finetune", 1), ("finetune", 2)]
    assert all(np.isfinite(e["loss"]) and e["loss"] >= 0 for e in history)
    assert np.all(np.diff([e["elapsed_seconds"] for e in history]) >= 0)
    repeat = raw.train(x, y, iter([x, x+1]), **args)
    for key, weight in model.state_dict().items():
        assert torch.equal(weight, repeat.state_dict()[key])
    path = tmp_path / "model.pt"
    v2_models.save([model], path, raw.spec(2))
    restored = v2_models.load(path, "cpu")
    cdf = rescnn.scores(restored, x)
    np.testing.assert_array_equal(cdf, rescnn.scores([model], x))
    np.testing.assert_allclose(cdf[:, -1], 1, atol=1e-6)


def test_reject_short_iterator_bad_targets_and_nonfinite_raw():
    """Check for missing raw batches, invalid contact labels and nonfinite force values."""
    x, y = data()
    args = dict(seed=4, device="cpu", ssl_steps=1, finetune_epochs=1)
    with pytest.raises(ValueError, match="Missing raw batch"):
        raw.train(x, y, iter(()), **args)
    with pytest.raises(ValueError, match="CDF"):
        raw.train(x, y[:, ::-1], [x], **args)
    with pytest.raises(ValueError, match="finite"):
        raw.train(x, y, [np.full_like(x, np.nan)], **args)
    with pytest.raises(ValueError, match="raw batches"):
        raw.train(x, y, None, **args)
