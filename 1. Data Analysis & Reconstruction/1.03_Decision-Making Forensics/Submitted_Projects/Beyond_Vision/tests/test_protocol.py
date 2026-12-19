"""Protected-label guards and freeze records, exercised on MOCK data only."""
import json
import pickle

import numpy as np
import pytest

from conftest import mock_record, mock_trace, write_record
from dmf import dataset, io, protocol

DEV, LOCKED = dataset.DEV_STEPS, dataset.LOCKED_STEPS


def choices(root, trace, steps):
    return dataset.load_choices(trace, steps, data_dir=root / "data", root=root, purpose="test")


def expected(seed, steps):
    return np.array([(t * 7 + seed) % io.N_CAND for t in steps])


# ------------------------------------------------------------------ step and trace validation
@pytest.mark.parametrize("steps", [np.array([-1]), np.array([0, -30]), np.array([100]), np.array([0.0, 1.0]),
                                   np.array([True, False]), np.array([[0, 1]]), np.array(3)])
def test_invalid_step_arrays_are_rejected(mock_project, steps):
    with pytest.raises(ValueError):
        choices(mock_project, "gpt0", steps)


def test_negative_index_cannot_reach_a_locked_label(mock_project):
    # step -1 would be step 99 under Python indexing (review round 2, P0-1)
    with pytest.raises(ValueError):
        choices(mock_project, "gpt0", np.array([-1]))
    write_record(mock_project, "gpt01", mock_record(mock_project, protocol.GPT01_SCHEMA))
    with pytest.raises(ValueError):
        choices(mock_project, "gpt2", np.array([-1]))


def test_unknown_trace_is_rejected(mock_project):
    for name in ("gpt3", "simulated7", "../gpt0", ""):
        with pytest.raises(ValueError):
            choices(mock_project, name, DEV)


def test_unprotected_dev_labels_need_no_record(mock_project):
    assert np.array_equal(choices(mock_project, "gpt0", DEV), expected(1, DEV))
    assert not (mock_project / protocol.ACCESS_LOG).exists()       # nothing protected was read


# ----------------------------------------------------------------------- gpt2 guard (D-013)
def test_gpt2_needs_a_valid_record_not_just_a_file(mock_project):
    target = mock_project / protocol.GPT01_FREEZE_FILE
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt2", DEV)
    target.parent.mkdir(parents=True)
    for content in ("", "{}", "[]", '{"status": "FROZEN"}'):
        target.write_text(content)
        with pytest.raises(dataset.LockedDataError):
            choices(mock_project, "gpt2", DEV)


@pytest.mark.parametrize("changes", [
    {"status": "PREVIEW - not a freeze; gpt2 labels remain locked"},
    {"schema": protocol.FINAL_SCHEMA},
    {"authorisation": {}},
    {"models": {"gpt0/raw": {"pointer": "nowhere"}}},
    {"roles": {"transfer_primary": {"gpt0": "gpt9/selected"}}},
    {"feature_names": ["std", "mean"]},                           # column order no longer matches
    {"data_sha256": {}},
])
def test_gpt2_guard_rejects_defective_records(mock_project, changes):
    write_record(mock_project, "gpt01", mock_record(mock_project, **{"schema": protocol.GPT01_SCHEMA, **changes}))
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt2", DEV)


def test_gpt2_guard_rejects_unsealed_and_altered_records(mock_project):
    record = mock_record(mock_project, protocol.GPT01_SCHEMA)
    write_record(mock_project, "gpt01", record, sealed=False)
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt2", DEV)
    sealed = protocol.seal(record)
    sealed["models"]["gpt0/raw"]["coef"][0] = 9.0                  # edited after sealing
    (mock_project / protocol.GPT01_FREEZE_FILE).write_text(json.dumps(sealed))
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt2", DEV)


def test_gpt2_guard_rejects_changed_data(mock_project):
    write_record(mock_project, "gpt01", mock_record(mock_project, protocol.GPT01_SCHEMA))
    with open(io.trace_path("gpt2", mock_project / "data"), "wb") as fh:
        pickle.dump(mock_trace(3), fh)
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt2", DEV)


def test_valid_gpt01_record_unlocks_gpt2_dev_only_and_logs_the_read(mock_project):
    write_record(mock_project, "gpt01", mock_record(mock_project, protocol.GPT01_SCHEMA))
    assert np.array_equal(choices(mock_project, "gpt2", DEV), expected(2, DEV))
    log = [json.loads(line) for line in (mock_project / protocol.ACCESS_LOG).read_text().splitlines()]
    assert len(log) == 1 and log[0]["trace"] == "gpt2" and (log[0]["first_step"], log[0]["last_step"]) == (0, 69)
    for steps in (LOCKED, np.array([0, 70]), np.array([99])):
        with pytest.raises(dataset.LockedDataError):
            choices(mock_project, "gpt2", steps)
        with pytest.raises(dataset.LockedDataError):
            choices(mock_project, "gpt0", steps)
    assert len((mock_project / protocol.ACCESS_LOG).read_text().splitlines()) == 1


# --------------------------------------------------------------------- LOCKED guard (D-012)
def test_locked_steps_need_a_valid_final_record(mock_project):
    write_record(mock_project, "final", mock_record(mock_project, protocol.GPT01_SCHEMA))   # wrong schema
    with pytest.raises(dataset.LockedDataError):
        choices(mock_project, "gpt0", LOCKED)
    write_record(mock_project, "final", mock_record(mock_project, protocol.FINAL_SCHEMA))
    assert np.array_equal(choices(mock_project, "gpt0", LOCKED), expected(1, LOCKED))
    with pytest.raises(dataset.LockedDataError):                   # gpt2 LOCKED needs both records
        choices(mock_project, "gpt2", LOCKED)
    write_record(mock_project, "gpt01", mock_record(mock_project, protocol.GPT01_SCHEMA))
    assert np.array_equal(choices(mock_project, "gpt2", LOCKED), expected(2, LOCKED))


# ------------------------------------------------------------- strict (application) checks
@pytest.mark.parametrize("rel, text", [("src/mock_code.py", "x = 2\n"), ("docs/MOCK_PROTOCOL.md", "edited\n"),
                                       ("configs/mock.json", '{"seed": 2}')])
def test_strict_verification_detects_changed_files(mock_project, rel, text):
    write_record(mock_project, "gpt01", mock_record(mock_project, protocol.GPT01_SCHEMA))
    protocol.verify(mock_project, "gpt01", mock_project / "data", strict=True)
    (mock_project / rel).write_text(text)
    protocol.verify(mock_project, "gpt01", mock_project / "data")              # reading labels still allowed
    with pytest.raises(protocol.FreezeError):
        protocol.verify(mock_project, "gpt01", mock_project / "data", strict=True)
    (mock_project / rel).unlink()
    with pytest.raises(protocol.FreezeError):
        protocol.verify(mock_project, "gpt01", mock_project / "data", strict=True)


def test_write_once_never_overwrites(tmp_path):
    target = tmp_path / "out" / "result.json"
    protocol.write_once(target, "first")
    with pytest.raises(FileExistsError):
        protocol.write_once(target, "second")
    assert target.read_text() == "first" and list(target.parent.iterdir()) == [target]


# ---------------------------------------------- candidate loading is separate from the labels
def test_candidate_loading_never_reads_selection_fields(mock_project):
    with open(io.trace_path("gpt2", mock_project / "data"), "wb") as fh:
        pickle.dump(mock_trace(4, selection=999), fh)              # every selection is invalid
    assert io.load_candidates("gpt2", mock_project / "data").shape == (100, 20, 20, 20)
    with pytest.raises(ValueError):
        io.load_selections("gpt2", mock_project / "data", np.arange(3))


def test_label_validation_is_scoped_to_the_requested_steps(mock_project):
    trace = mock_trace(5)
    trace[80]["selected_candidate"] = 999                          # a bad value in an unrequested step
    with open(io.trace_path("gpt0", mock_project / "data"), "wb") as fh:
        pickle.dump(trace, fh)
    assert np.array_equal(choices(mock_project, "gpt0", DEV), expected(5, DEV))
