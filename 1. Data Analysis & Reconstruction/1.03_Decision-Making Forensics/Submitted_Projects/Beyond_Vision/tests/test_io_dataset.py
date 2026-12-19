import io as _io
import pickle

import numpy as np
import pytest

from dmf import dataset, io


def test_restricted_unpickler_blocks_foreign_globals():
    payload = pickle.dumps(print)  # a harmless builtin, but not on the allow-list
    with pytest.raises(pickle.UnpicklingError):
        io.RestrictedUnpickler(_io.BytesIO(payload)).load()


@pytest.mark.needs_raw_data
def test_candidate_sets_shape_and_image_identity():
    sets = dataset.load_candidate_sets()
    img = io.load_patch_image(io.project_root() / "data").astype(np.float64)
    rng = np.random.default_rng(0)
    for cs in sets.values():
        assert cs.patches.shape == (100, 20, 20, 20)
        assert cs.positions.shape == (100, 20, 2)
        for t, j in zip(rng.integers(0, 100, 50), rng.integers(0, 20, 50)):
            x, y = cs.positions[t, j]
            assert np.array_equal(cs.patches[t, j], img[y - 10:y + 10, x - 10:x + 10])
    assert not np.array_equal(sets["A"].patches, sets["B"].patches)


def test_dev_and_locked_steps_are_disjoint_and_complete():
    assert set(dataset.DEV_STEPS) & set(dataset.LOCKED_STEPS) == set()
    assert sorted(set(dataset.DEV_STEPS) | set(dataset.LOCKED_STEPS)) == list(range(100))


def test_locked_labels_are_refused_before_freeze(tmp_path):
    with pytest.raises(dataset.LockedDataError):
        dataset.load_choices("gpt0", dataset.LOCKED_STEPS, root=tmp_path)
    with pytest.raises(dataset.LockedDataError):
        dataset.load_choices("gpt0", np.array([0, 70]), root=tmp_path)


def test_gpt2_labels_are_refused_before_gpt01_freeze(tmp_path):
    with pytest.raises(dataset.LockedDataError):
        dataset.load_choices("gpt2", dataset.DEV_STEPS, root=tmp_path)


def test_real_data_guard_rejects_negative_steps_and_empty_marker_files(tmp_path):
    # the refusals happen before any label is read; a bare marker file is not a freeze
    with pytest.raises(ValueError):
        dataset.load_choices("gpt0", np.array([-1]), root=tmp_path)
    for rel in (dataset.FINAL_FREEZE_FILE, dataset.GPT01_FREEZE_FILE):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}")
    with pytest.raises(dataset.LockedDataError):
        dataset.load_choices("gpt0", dataset.LOCKED_STEPS, root=tmp_path)
    with pytest.raises(dataset.LockedDataError):
        dataset.load_choices("gpt2", dataset.DEV_STEPS, root=tmp_path)


@pytest.mark.needs_raw_data
def test_dev_choices_load_in_step_order(tmp_path):
    y = dataset.load_choices("gpt0", dataset.DEV_STEPS, root=tmp_path)
    assert y.shape == (70,) and y.min() >= 0 and y.max() <= 19
    assert np.array_equal(y[:5], dataset.load_choices("gpt0", np.arange(5), root=tmp_path))
