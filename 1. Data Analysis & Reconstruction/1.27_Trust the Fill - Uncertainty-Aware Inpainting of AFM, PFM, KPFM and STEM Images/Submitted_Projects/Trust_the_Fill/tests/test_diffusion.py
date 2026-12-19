import numpy as np
import pytest

torch = pytest.importorskip("torch")

from examples import diffusion
from trustfill.api import Input


def _batch(seed: int, size: int = 16) -> dict[str, torch.Tensor]:
    """Batch with an original gap M (left columns) and a holdout H (scattered), no overlap."""
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(2, size, size, generator=generator)
    original = torch.zeros(2, size, size, dtype=torch.bool)
    original[:, :, :3] = True
    holdout = (torch.rand(2, size, size, generator=generator) < 0.3) & ~original
    mask = original | holdout
    fill = torch.full((2, size, size), 0.5)
    inputs = torch.stack((torch.where(mask, 0.0, image), mask.float(), fill), dim=1)
    return {"inputs": inputs, "target": torch.where(holdout, image, 0.0), "holdout": holdout, "mask": mask}


class _Spy(torch.nn.Module):
    """Records the network inputs and returns a prediction that depends on them."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.inputs = None

    def forward(self, inputs: torch.Tensor, time_fraction: torch.Tensor) -> torch.Tensor:
        self.inputs = inputs
        return self.scale * inputs[:, 0, :, :]


def test_network_is_small_and_uses_group_norm_only():
    network = diffusion.DenoisingUNet()
    assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in network.modules())
    assert sum(parameter.numel() for parameter in network.parameters()) < 5_000_000
    output = network(torch.randn(3, 3, 32, 32), torch.rand(3))
    assert output.shape == (3, 32, 32)


def test_loss_ignores_original_gap_and_keeps_visible_pixels_clean():
    batch = _batch(0)
    spy = _Spy()
    torch.manual_seed(1)
    loss = diffusion.compute_loss(spy, batch)
    noisy, condition, mask = spy.inputs[:, 0, :, :], spy.inputs[:, 1, :, :], spy.inputs[:, 2, :, :] > 0.5
    assert torch.equal(noisy[~mask], condition[~mask]) and torch.isfinite(noisy).all()
    # Values in M never enter the loss: a garbage target there changes nothing.
    original = batch["mask"] & ~batch["holdout"]
    garbage = {**batch, "target": torch.where(original, 1e6, batch["target"])}
    torch.manual_seed(1)
    assert diffusion.compute_loss(spy, garbage).item() == pytest.approx(loss.item())
    # M is noised from the axes fill placeholder.
    torch.manual_seed(1)
    diffusion.compute_loss(spy, {**batch, "inputs": batch["inputs"].clone().index_fill_(1, torch.tensor([2]), 3.0)})
    assert not torch.equal(spy.inputs[:, 0, :, :][original], noisy[original])


def test_sampling_keeps_visible_pixels_and_is_reproducible():
    predict = diffusion.build({"samples": 3, "sampling_steps": 4})
    rng = np.random.default_rng(2)
    image = rng.normal(5, 2, size=(30, 36))
    mask = rng.random((30, 36)) < 0.4
    x = Input(np.where(mask, np.nan, image), mask, "stem", "lakes", {}, 7)
    first, second = predict(x), predict(x)
    np.testing.assert_array_equal(first.mean, second.mean)
    assert first.mean.shape == first.std_raw.shape == (30, 36)
    np.testing.assert_allclose(first.mean[~mask], image[~mask], rtol=1e-5)
    assert (first.std_raw[~mask] < 1e-6).all() and (first.std_raw[mask] > 0).all()
    assert first.metadata["samples"] == 3 and first.metadata["seconds"] > 0
    other = predict(Input(x.image, mask, "stem", "lakes", {}, 8))
    assert not np.array_equal(first.mean, other.mean)


def test_float16_is_rejected():
    with pytest.raises(ValueError, match="float16"):
        diffusion.autocast_type("float16")
