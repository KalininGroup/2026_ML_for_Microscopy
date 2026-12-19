import numpy as np
import pytest

torch = pytest.importorskip("torch")

from examples import pretrain_common as common
from trustfill.api import Input, TrainingExample


def _identity(image: np.ndarray, mask: np.ndarray, kind: str) -> np.ndarray:
    """Zero-filled image and mask as two channels, shape (2, height, width)."""
    return np.stack((np.where(mask, 0.0, image), mask)).astype(np.float32)


def _example(image: np.ndarray, holdout: np.ndarray, dataset: str) -> TrainingExample:
    mask = np.isnan(image) | holdout
    x = Input(np.where(mask, np.nan, image), mask, dataset, "blobs", {}, 0)
    return TrainingExample(x, np.where(holdout, image, np.nan), holdout)


def test_recover_images_removes_repeats_and_keeps_original_gap():
    rng = np.random.default_rng(0)
    image = rng.normal(size=(16, 16)).astype(np.float32)
    image[12:, :] = np.nan
    other = rng.normal(size=(16, 16)).astype(np.float32)
    examples = []
    for seed in range(3):
        holdout = (np.random.default_rng(seed).random((16, 16)) < 0.3) & ~np.isnan(image)
        examples.append(_example(image, holdout, "afm_height"))
    examples.append(_example(other, np.eye(16, dtype=bool), "stem"))
    images = common.recover_images(examples)
    assert [len(images["afm_height"]), len(images["stem"])] == [1, 1]
    np.testing.assert_array_equal(images["afm_height"][0], image)
    assert len(common.image_digests(images)) == 2


def test_masked_sample_uses_only_visible_statistics():
    rng = np.random.default_rng(1)
    image = rng.normal(5, 3, size=(40, 40)).astype(np.float32)
    image[30:, :] = np.nan
    source = common.ImageSource("afm_height", [image], ("lakes", "cutoff", "scan_lines"), 1.0, False)
    for _ in range(20):
        sample = common.masked_sample(source, rng, _identity)
        holdout, mask = sample["holdout"], sample["mask"]
        assert holdout.any() and not (holdout & ~mask).any()
        visible = sample["inputs"][0, :, :][~mask]
        np.testing.assert_allclose([visible.mean(), visible.std()], [0, 1], atol=1e-5)
        assert (sample["target"][~holdout] == 0).all()
        # Original cutoff images are never flipped vertically or rotated: the gap stays at the bottom.
        assert mask[30:, :].all()


def test_stream_respects_warwick_masks_and_balances_sources():
    rng = np.random.default_rng(2)
    small = common.ImageSource("warwick", [rng.normal(size=(96, 96)).astype(np.float32)], ("scan_lines",), 1.0, True)
    large = common.ImageSource("simulated_graphene", [rng.normal(size=(64, 64)).astype(np.float32)], ("cutoff",), 1.0, True)
    stream = common.MaskedImageStream([small, large], _identity, 2, seed=3)
    sizes = [stream.batch(rng)["inputs"].shape[-1] for _ in range(200)]
    assert set(sizes) == {64, 96}
    assert 70 < sizes.count(96) < 130
    batch = stream.batch(np.random.default_rng(4))
    assert batch["inputs"].shape[:2] == (2, 2) and batch["holdout"].dtype == torch.bool


def test_stream_mixes_sources_of_equal_size_within_a_batch():
    rng = np.random.default_rng(8)
    scattered = common.ImageSource("afm_height", [rng.normal(size=(32, 32)).astype(np.float32)], ("dropped_pixels",), 1.0, False)
    cut = common.ImageSource("kpfm", [rng.normal(size=(48, 32)).astype(np.float32)], ("cutoff",), 1.0, False)
    stream = common.MaskedImageStream([scattered, cut], _identity, 16, seed=9)
    # Both sources crop to 32 px; a cutoff holdout covers the complete last row, 30 % dropped pixels never do.
    for _ in range(5):
        cutoff_samples = int(stream.batch(rng)["holdout"][:, -1, :].all(dim=1).sum())
        assert 0 < cutoff_samples < 16


def test_holdout_loss_averages_per_image_first():
    prediction = torch.zeros(2, 4, 4)
    target = torch.ones(2, 4, 4)
    holdout = torch.zeros(2, 4, 4, dtype=torch.bool)
    holdout[0, :, :] = True
    holdout[1, 0, 0] = True
    target[1, 0, 0] = 3.0
    loss = common.holdout_loss(prediction, {"target": target, "holdout": holdout})
    assert loss.item() == pytest.approx((1.0 + 9.0) / 2)




def test_learning_rate_warms_up_and_decays():
    rates = [common.learning_rate(step, 100, 1.0) for step in range(100)]
    assert rates[0] < rates[4] == pytest.approx(1.0)
    assert rates[-1] == pytest.approx(common.FINAL_LEARNING_RATE_FRACTION, abs=0.01)


def test_family_of():
    assert common.family_of("kpfm") == "spm" and common.family_of("stem") == "stem"
    with pytest.raises(ValueError):
        common.family_of("unknown")


def test_external_sources_zoom_weight_and_split_by_group(tmp_path):
    rng = np.random.default_rng(7)
    for name, count, size in (("mos2", 60, 24), ("basno3", 4, 48)):
        np.savez(tmp_path / f"{name}.npz", images=rng.normal(size=(count, size, size)).astype(np.float32),
                 sample_ids=np.array([f"g{index // 2}" for index in range(count)]), source="synthetic", license="test")
    train = common.external_sources(tmp_path, "spm", validation=False)
    held_out = common.external_sources(tmp_path, "spm", validation=True)
    mos2 = {source.name: source for source in train}["mos2"]
    assert mos2.images[0].shape == (48, 48) and not mos2.rotate
    assert mos2.weight == sum(image.size for image in mos2.images)
    counts = {source.name: len(source.images) for source in train}
    for source in held_out:
        counts[source.name] += len(source.images)
    assert counts == {"mos2": 60, "basno3": 4}
    # Both images of a group stay on one side of the split.
    assert all(len(source.images) % 2 == 0 for source in train + held_out)




def test_mode_gap_detects_batch_statistics():
    rng = np.random.default_rng(12)
    source = common.ImageSource("stem", [rng.normal(size=(32, 32)).astype(np.float32)], ("blobs",), 1.0, True)
    batches = {"stem": [common.MaskedImageStream([source], _identity, 4, seed=13).batch(rng)]}
    torch.manual_seed(0)
    batch_norm = torch.nn.Sequential(torch.nn.Conv2d(2, 1, 3, padding=1), torch.nn.BatchNorm2d(1))
    plain = torch.nn.Conv2d(2, 1, 3, padding=1)

    def output(network, batch):
        return network(batch["inputs"])[:, 0, :, :]

    device = torch.device("cpu")
    assert common.mode_gap({"stem": batch_norm}, batches, output, device, None)["stem_relative_mode_gap"] > 0.1
    assert common.mode_gap({"stem": plain}, batches, output, device, None)["stem_relative_mode_gap"] == 0
