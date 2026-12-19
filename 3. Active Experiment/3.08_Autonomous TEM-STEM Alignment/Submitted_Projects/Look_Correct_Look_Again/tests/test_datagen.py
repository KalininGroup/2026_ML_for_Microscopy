"""Smoke tests for the data generator with a stand-in microscope (no simulator)."""

import numpy as np
import pytest

from tem_align import config as config_module
from tem_align import datagen
from tem_align.aberrations import Aberrations, sample_prior, to_polar, to_vector
from tests.fakes import FakeMicroscope

pytestmark = pytest.mark.smoke


def test_set_true_state_reaches_the_wanted_optics_up_to_knob_rounding():
    m = FakeMicroscope()
    wanted = sample_prior(np.random.default_rng(2)).scaled(0.05)
    reached = datagen.set_true_state(m, m.hidden, wanted)
    diff = np.abs(reached.as_array() - wanted.as_array())
    assert diff[0] <= 0.05 + 1e-9  # defocus knob resolution
    assert np.all(diff[1:] < 1e-9)


def test_label_reports_the_rounded_state_not_the_request():
    m = FakeMicroscope()
    wanted = Aberrations(c1_nm=0.04)
    reached = datagen.set_true_state(m, m.hidden, wanted)
    assert reached.c1_nm == pytest.approx(m.defocus + m.hidden.c1_nm)


def test_record_sample_shapes_offsets_and_restored_defocus():
    m = FakeMicroscope()
    stack, label = datagen.record_sample(m, m.hidden, Aberrations(), (0.0, -20.0, 20.0))
    assert stack.shape == (3, 8, 8) and stack.dtype == np.float16 and label.shape == (10,)
    base = m.acquired_at[0]
    assert m.acquired_at == pytest.approx([base, base - 20, base + 20]) and m.defocus == base


def test_generate_is_reproducible_and_one_seed_per_sample():
    cfg = config_module.load()
    dg = datagen.DatagenConfig(seed_start=200_000, samples=4, offsets_nm=(0.0, 20.0))
    a = datagen.generate(FakeMicroscope(), cfg, dg)
    b = datagen.generate(FakeMicroscope(), cfg, dg)
    assert a["images"].shape == (4, 2, 8, 8) and list(a["seeds"]) == [200_000, 200_001, 200_002, 200_003]
    assert np.array_equal(a["labels"], b["labels"])


def test_sample_state_covers_small_and_full_scale():
    rng = np.random.default_rng(0)
    dg = datagen.DatagenConfig()
    b2 = np.array([np.hypot(*datagen.sample_state(rng, dg).b2_nm) for _ in range(400)])
    assert b2.min() < 20 and b2.max() > 1500  # from inside the score tolerance to the episode start


def test_training_seeds_may_not_touch_dev_or_holdout(tmp_path):
    cfg = config_module.load()
    with pytest.raises(ValueError, match="overlap"):
        datagen.generate_shards(cfg, datagen.DatagenConfig(seed_start=1000, samples=10), tmp_path, 1, 1)


def test_first_offset_must_be_zero():
    with pytest.raises(ValueError):
        datagen.DatagenConfig(offsets_nm=(20.0, 0.0))


def test_polar_helpers_agree_with_fake_knobs():
    assert to_polar(to_vector(3.0, 10.0, 2), 2) == pytest.approx((3.0, 10.0))


@pytest.mark.sim
def test_labels_reproduce_the_simulator_score():
    """If the label is the true state, our phase error of it equals the simulator's."""
    from tem_align import simulator
    from tem_align.aberrations import phase_error

    cfg = config_module.load()
    m = simulator.connect(cfg)
    rng = np.random.default_rng(0)
    try:
        for seed in (200_000, 200_001, 200_002):
            m.set(kV=cfg.kv)
            m.challenge("corrector-ronch", seed=seed)
            hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"])
            for scale in (1.0, 0.05, 0.01):
                wanted = sample_prior(rng).scaled(scale)
                reached = datagen.set_true_state(m, hidden, wanted)
                truth = m.score()["phase_error"]
                ours = phase_error(reached, cfg.wavelength_pm, cfg.score_cone_mrad)
                assert ours == pytest.approx(truth, rel=0.01, abs=0.02)
            m.end_challenge()
    finally:
        m.close()


def test_bin_images_averages_blocks_and_rejects_odd_sizes():
    frames = np.arange(16, dtype=np.float16).reshape(1, 4, 4)
    assert datagen.bin_images(frames, 2).tolist() == [[[2.5, 4.5], [10.5, 12.5]]]
    with pytest.raises(ValueError):
        datagen.bin_images(np.zeros((1, 5, 5), dtype=np.float16), 2)


def test_bin_shards_keeps_labels_and_records_the_factor(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    (src / "provenance.json").write_text("{}")
    labels = np.arange(20, dtype=np.float32).reshape(2, 10)
    np.savez(src / "shard_0000.npz", images=np.ones((2, 3, 8, 8), dtype=np.float16), labels=labels)
    assert datagen.bin_shards(src, dst, 2, workers=1) == 1
    with np.load(dst / "shard_0000.npz") as shard:
        assert shard["images"].shape == (2, 3, 4, 4) and int(shard["bin_factor"]) == 2
        assert np.array_equal(shard["labels"], labels)
