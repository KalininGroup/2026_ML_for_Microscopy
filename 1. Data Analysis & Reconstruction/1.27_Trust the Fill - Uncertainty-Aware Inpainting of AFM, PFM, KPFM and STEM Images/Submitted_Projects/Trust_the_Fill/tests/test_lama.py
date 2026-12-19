import pytest

torch = pytest.importorskip("torch")

from examples import lama, lama_convert
from examples.lama_ffc import FourierUnit


class _Identity(torch.nn.Module):
    """Stand-in generator that returns its three scaled image channels."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :3, :, :]


def _batch(seed: int, size: int = 32) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(4, size, size, generator=generator)
    mask = torch.rand(4, size, size, generator=generator) < 0.3
    inputs = torch.stack((torch.where(mask, 0.0, image), mask.float()), dim=1)
    return {"inputs": inputs, "target": torch.where(mask, image, 0.0), "holdout": mask}


def test_range_mapping_restores_visible_values():
    network = lama.LamaInpainter()
    network.generator = _Identity()
    batch = _batch(0)
    output = network(batch["inputs"])
    visible = ~batch["holdout"]
    torch.testing.assert_close(output[visible], batch["inputs"][:, 0, :, :][visible], rtol=1e-5, atol=1e-5)


def test_frozen_batch_norm_makes_train_and_eval_identical():
    torch.manual_seed(0)
    network = lama.LamaInpainter()
    statistics = {name: value.clone() for name, value in network.state_dict().items() if "running" in name}
    batch = _batch(1)
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
    loss = lama.compute_loss(network.train(), batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert all(torch.equal(value, statistics[name]) for name, value in network.state_dict().items() if "running" in name)
    with torch.no_grad():
        training = network.train()(batch["inputs"])
        evaluation = network.eval()(batch["inputs"])
        single = network.eval()(batch["inputs"][:1, :, :, :])
    torch.testing.assert_close(training, evaluation)
    torch.testing.assert_close(single, evaluation[:1, :, :], rtol=1e-4, atol=1e-5)


def test_fourier_unit_stays_float32_under_autocast():
    unit = FourierUnit(4, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = unit(torch.randn(2, 4, 16, 16).to(torch.bfloat16))
    assert output.dtype == torch.float32 and output.shape == (2, 4, 16, 16)




def test_convert_rejects_wrong_checksum(tmp_path, monkeypatch):
    (tmp_path / "best.ckpt").write_bytes(b"not the big-lama checkpoint")
    monkeypatch.setattr("sys.argv", ["lama_convert", "--checkpoint", str(tmp_path / "best.ckpt"), "--output", str(tmp_path / "out.pt")])
    with pytest.raises(ValueError, match="does not start with fccb7adffd53"):
        lama_convert.main()
    assert not (tmp_path / "out.pt").exists()


def test_rejects_foreign_checkpoint(tmp_path):
    torch.save({"format": "resunet-v2"}, tmp_path / "foreign.pt")
    with pytest.raises(ValueError):
        lama.load_networks(tmp_path / "foreign.pt", torch.device("cpu"))
