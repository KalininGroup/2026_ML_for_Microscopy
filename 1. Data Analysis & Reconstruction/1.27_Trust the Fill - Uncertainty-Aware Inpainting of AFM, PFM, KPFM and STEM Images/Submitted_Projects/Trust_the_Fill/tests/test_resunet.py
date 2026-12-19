import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from examples import resunet
from trustfill.api import Input
from trustfill.reference import axes


def _input(shape: tuple[int, int], dataset: str, kind: str, seed: int) -> Input:
    rng = np.random.default_rng(seed)
    image = rng.normal(3, 2, size=shape)
    mask = rng.random(shape) < 0.3
    mask[:, : shape[1] // 4] |= kind == "cutoff"
    return Input(np.where(mask, np.nan, image), mask, dataset, kind, {}, seed)


@pytest.mark.parametrize("shape", [(64, 64), (100, 120)])
def test_untrained_network_returns_axes_fill(shape):
    predict = resunet.build({"device": "cpu"})
    for dataset, kind in (("afm_height", "lakes"), ("stem", "cutoff")):
        x = _input(shape, dataset, kind, 1)
        prediction = predict(x)
        assert prediction.mean.shape == shape
        np.testing.assert_allclose(prediction.mean, axes(x).mean, rtol=1e-5, atol=1e-5)


def test_features_use_visible_pixels_only():
    x = _input((32, 32), "kpfm", "blobs", 2)
    inputs = resunet.features(x.image, x.mask, x.mask_kind)
    assert inputs.shape == (3, 32, 32) and np.isfinite(inputs).all()
    np.testing.assert_array_equal(inputs[0, :, :][~x.mask], x.image[~x.mask].astype(np.float32))
    assert (inputs[2, :, :][~x.mask] == 0).all() and (inputs[2, :, :][x.mask] > 0).all()




def test_rejects_foreign_checkpoint(tmp_path):
    torch.save({"format": "other"}, tmp_path / "foreign.pt")
    with pytest.raises(ValueError):
        resunet.load_networks(tmp_path / "foreign.pt", torch.device("cpu"))


def test_training_and_inference_normalize_identically():
    torch.manual_seed(0)
    network = resunet.ResidualUNet()
    encoder_statistics = {name: value.clone() for name, value in network.state_dict().items() if "running" in name}
    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in network.decoder.modules())
    inputs = torch.randn(4, 3, 64, 64)
    target = torch.randn(4, 64, 64)
    holdout = torch.rand(4, 64, 64) < 0.3
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    for _ in range(2):
        loss = resunet.compute_loss(network.train(), {"inputs": inputs, "target": target, "holdout": holdout})
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    for name, value in network.state_dict().items():
        if "running" in name:
            assert torch.equal(value, encoder_statistics[name]), name
    with torch.no_grad():
        training = network.train()(inputs)
        evaluation = network.eval()(inputs)
        single = network.eval()(inputs[:1, :, :, :])
    assert not torch.allclose(training, inputs[:, 0, :, :])
    torch.testing.assert_close(training, evaluation)
    # A sample's output does not depend on the rest of its batch.
    torch.testing.assert_close(single, evaluation[:1, :, :], rtol=1e-4, atol=1e-5)
