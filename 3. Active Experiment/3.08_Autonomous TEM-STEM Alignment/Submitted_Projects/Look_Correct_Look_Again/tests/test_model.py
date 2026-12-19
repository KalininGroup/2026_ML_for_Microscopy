"""Smoke tests for the estimator (skipped where torch is not installed)."""

import numpy as np
import pytest

from tem_align import config as config_module
from tem_align.train import one_step_report

pytestmark = pytest.mark.smoke


def test_encode_decode_roundtrip_and_output_shape():
    torch = pytest.importorskip("torch")
    from tem_align.model import RonchNet, decode, encode

    values = torch.tensor([[0.5, -30.0, 100.0, -2.0, 2000.0, -10.0, 0.0, 900.0, 7.0, -0.1]])
    assert torch.allclose(decode(encode(values)), values, rtol=1e-4, atol=1e-4)
    net = RonchNet(frames=2, width=4, size=64)
    assert net(torch.zeros(3, 2, 64, 64)).shape == (3, 10)


def test_native_frames_are_binned_inside_the_model():
    torch = pytest.importorskip("torch")
    from tem_align.model import RonchNet

    net = RonchNet(frames=2, width=4, size=64, input_bin=2).eval()
    native = torch.rand(1, 2, 128, 128)
    binned = torch.nn.functional.avg_pool2d(native, 2)
    assert torch.allclose(net(native), net(binned), atol=1e-6)
    with pytest.raises(ValueError):
        net(torch.rand(1, 2, 96, 96))


def test_image_size_must_be_a_multiple_of_64():
    pytest.importorskip("torch")
    from tem_align.model import RonchNet

    with pytest.raises(ValueError):
        RonchNet(size=100)


def test_tiny_training_run_overfits_and_writes_a_model(tmp_path):
    torch = pytest.importorskip("torch")
    from tem_align.train import TrainConfig, train

    rng = np.random.default_rng(0)
    for i in range(3):
        labels = np.zeros((16, 10), dtype=np.float32)
        labels[:, :2] = rng.normal(size=(16, 2)) * 5  # only what the images below carry
        images = np.broadcast_to(labels[:, :2, None, None], (16, 2, 64, 64)).astype(np.float16)
        images = np.concatenate([images, np.zeros_like(images[:, :1])], axis=1)  # an unused third frame
        np.savez(tmp_path / f"shard_{i:04d}.npz", images=images, labels=labels,
                 offsets_nm=np.array([0.0, 20.0, -20.0], dtype=np.float32))
    torch.set_num_threads(2)
    tc = TrainConfig(epochs=30, batch_size=16, lr=3e-3, width=4, val_shards=1, frames=(0, 1))
    result = train(config_module.load(), tc, tmp_path, tmp_path / "run", device="cpu")
    saved = torch.load(tmp_path / "run" / "model.pt", weights_only=True)
    assert saved["frames"] == 2 and saved["offsets_nm"] == [0.0, 20.0]  # the selected offsets
    assert result["history"][-1]["train_loss"] < 0.5 * result["history"][0]["train_loss"]


def test_one_step_report_perfect_and_useless_predictions():
    cfg = config_module.load()
    labels = np.zeros((4, 10), dtype=np.float32)
    labels[:, 0] = [0.5, 2.0, 8.0, 30.0]  # defocus residuals in nm
    perfect = one_step_report(labels, labels.copy(), cfg)
    assert all(b["after_median"] == 0 and b["score_mean_after"] == 100 for b in perfect["bins"])
    useless = one_step_report(labels, np.zeros_like(labels), cfg)
    assert all(b["improved_fraction"] == 0 for b in useless["bins"])
