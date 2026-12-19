"""The one-off LOCKED evaluator, end to end, on a MOCK project: fabricated traces in a temporary
directory, a fabricated freeze record, fabricated "LOCKED" selections. No real label is involved."""
import hashlib
import json

import numpy as np
import pytest

import audit_data
import freeze_final
import run_locked_eval as rle
from conftest import mock_record, mock_trace, write_record
from dmf import dataset, final, io, protocol, transfer

LOCKED = dataset.LOCKED_STEPS


def mock_designs(root):
    def designs(set_name, names, steps):
        patches = io.load_candidates({"A": "gpt0", "B": "gpt2"}[set_name], root / "data")[np.asarray(steps)].astype(float)
        raw = np.stack([patches.mean((-2, -1)), patches.std((-2, -1))], -1)
        return transfer.stack_representations(raw, raw)
    return designs


@pytest.fixture
def frozen_mock(mock_project):
    """A mock project with valid gpt01 and final records; returns (root, designs, unsealed final record)."""
    root = mock_project
    (root / "configs/mock.json").write_text('{"seed": 1, "bootstrap_ci_draws": 200}')
    write_record(root, "gpt01", mock_record(root, protocol.GPT01_SCHEMA))
    record = mock_record(root, protocol.FINAL_SCHEMA)
    record["models"].update({"gpt2/raw": dict(record["models"]["gpt0/raw"], coef=[-1.0, 2.0]),
                             "gpt2/selected": {"pointer": "gpt2/raw"}})
    record["comparators"] = {final.MEAN_BASELINE: final.rule_model("mean", "max")}
    record["analysis"] = {
        "rows": {"gpt0": ["gpt0/selected", final.MEAN_BASELINE], "gpt2": ["gpt2/selected", "gpt0/selected", final.MEAN_BASELINE]},
        "primary_endpoints": {"gpt0": "gpt0/selected", "gpt2": "gpt2/selected"}, "families": ["secondary"],
        "contrasts": [{"id": "gpt2_by_gpt0", "metric": "rank", "status": "confirmatory", "family": "secondary",
                       "expected_sign": -1, "terms": [["gpt2", "gpt0/selected", final.UNIFORM]]},
                      {"id": "own_vs_other", "metric": "logp", "status": "descriptive",
                       "terms": [["gpt2", "gpt2/selected", "gpt0/selected"]]}]}
    record["run"] = {"git_commit": "mock"}
    designs, predictors = mock_designs(root), final.all_predictors(record)
    record["locked_predictions"] = {
        s: {k: final.predict(predictors[k], designs(s, record["feature_names"], LOCKED), record["feature_names"]).tolist()
            for k in keys} for s, keys in final.needed_keys(record).items()}
    record["prediction_check"] = final.check_predictions(record, record["locked_predictions"], len(LOCKED))
    write_record(root, "final", record)
    return root, designs, record


def run(root, designs):
    return rle.evaluate_once(root, designs=designs, require_clean=False)


def locked_reads(root):
    log = root / protocol.ACCESS_LOG
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_one_run_writes_results_per_step_data_and_a_marker_then_refuses_forever(frozen_mock):
    root, designs, _ = frozen_mock
    res = run(root, designs)
    detail_text = (root / rle.PER_STEP).read_text()
    detail = json.loads(detail_text)
    assert res["per_step_file"]["sha256"] == hashlib.sha256(detail_text.encode()).hexdigest()
    assert detail["traces"]["gpt0"]["selected"] == [(t * 7 + 1) % io.N_CAND for t in LOCKED]      # the mock selections
    assert detail["traces"]["gpt2"]["steps"] == list(LOCKED)
    own = detail["traces"]["gpt2"]["predictors"]["gpt2/selected"]
    assert res["rows"]["gpt2"]["gpt2/selected"]["top1_hits"] == sum(a == b for a, b in zip(own["top1"], detail["traces"]["gpt2"]["selected"]))
    assert "logp_of_selected" in own and "logp_of_selected" not in detail["traces"]["gpt2"]["predictors"][final.MEAN_BASELINE]
    assert res["contrasts"]["gpt2_by_gpt0"]["exact_uniform_rank_test"]["p_two_sided"] <= 1
    assert json.loads((root / rle.ATTEMPT).read_text())["preflight"]["scoring_path_rehearsed_on_synthetic_labels"]
    assert len(locked_reads(root)) == 2                                          # one logged read per trace
    before = {rel: (root / rel).read_bytes() for rel in (rle.RESULT, rle.PER_STEP, rle.ATTEMPT)}
    with pytest.raises(rle.Refused, match="never run twice"):
        run(root, designs)
    assert before == {rel: (root / rel).read_bytes() for rel in before} and len(locked_reads(root)) == 2


def test_an_interrupted_run_cannot_be_repeated(frozen_mock, monkeypatch):
    root, designs, _ = frozen_mock
    real = dataset.load_choices

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(dataset, "load_choices", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(root, designs)
    assert (root / rle.ATTEMPT).exists() and not (root / rle.RESULT).exists()
    monkeypatch.setattr(dataset, "load_choices", real)
    with pytest.raises(rle.Refused, match="locked_eval_attempt"):
        run(root, designs)
    assert not (root / rle.RESULT).exists() and locked_reads(root) == []


def damage(kind):
    def apply(record):
        p = record["locked_predictions"]
        if kind == "missing":
            del p["B"]["gpt0/selected"]
        elif kind == "extra":
            p["A"]["unexpected"] = p["A"]["gpt0/selected"]
        elif kind == "short":
            p["B"]["gpt2/selected"] = p["B"]["gpt2/selected"][:-1]
        elif kind == "no collection":
            del p["B"]
        elif kind == "changed":
            p["A"]["gpt0/selected"][0][0] += 1e-6
        elif kind == "rule log score":
            record["analysis"]["contrasts"][1]["terms"] = [["gpt2", final.MEAN_BASELINE, "gpt0/selected"]]
        elif kind == "unknown predictor":
            record["analysis"]["rows"]["gpt0"].append("gpt9/selected")
    return apply


def test_a_record_with_a_non_finite_prediction_cannot_even_be_sealed(frozen_mock):
    _, _, record = frozen_mock
    record["locked_predictions"]["A"]["gpt0/selected"][3][4] = float("nan")
    with pytest.raises(ValueError):
        protocol.seal(record)
    with pytest.raises(ValueError):
        final.check_predictions(record, record["locked_predictions"], len(LOCKED))


@pytest.mark.parametrize("kind", ["missing", "extra", "short", "no collection", "changed", "rule log score",
                                  "unknown predictor"])
def test_defective_records_are_refused_before_the_marker_and_before_any_label(frozen_mock, kind):
    root, designs, record = frozen_mock
    damage(kind)(record)
    write_record(root, "final", record)                       # sealed again: the seal alone would not catch it
    with pytest.raises(rle.Refused):
        run(root, designs)
    assert not (root / rle.ATTEMPT).exists() and not (root / rle.RESULT).exists() and locked_reads(root) == []


def test_no_record_or_a_dirty_tree_means_no_attempt(frozen_mock):
    root, designs, _ = frozen_mock
    with pytest.raises(rle.Refused, match="clean git working tree"):          # the mock root is not a repository
        rle.evaluate_once(root, designs=designs)
    (root / protocol.FINAL_FREEZE_FILE).unlink()
    with pytest.raises(rle.Refused, match="LOCKED labels stay closed"):
        run(root, designs)
    assert not (root / rle.ATTEMPT).exists() and locked_reads(root) == []


def test_a_guard_that_would_refuse_one_trace_stops_the_run_before_the_marker(frozen_mock):
    root, designs, record = frozen_mock
    (root / protocol.GPT01_FREEZE_FILE).unlink()               # gpt2's LOCKED labels need this record as well
    with pytest.raises(rle.Refused, match="LOCKED labels stay closed"):
        run(root, designs)
    assert not (root / rle.ATTEMPT).exists() and locked_reads(root) == []
    write_record(root, "gpt01", mock_record(root, protocol.GPT01_SCHEMA))
    record["analysis"]["rows"]["simulated0"] = [final.MEAN_BASELINE]     # a trace with no data file in the mock project
    write_record(root, "final", record)
    with pytest.raises(rle.Refused):
        run(root, designs)
    assert not (root / rle.ATTEMPT).exists() and locked_reads(root) == []


# ----------------------------------------------------------------------------- freeze-side checks
def test_only_a_decision_row_in_which_the_lead_authorises_the_freeze_counts(tmp_path):
    (tmp_path / "docs").mkdir()
    title = freeze_final.AUTHORISING_TITLE
    (tmp_path / "docs/DECISION_LOG.md").write_text(
        "| ID | Date | Decision | Reason | Status |\n|---|---|---|---|---|\n"
        "| D-001 | d | Something else. | r | **approved** (lead, d) |\n"
        f"| D-002 | d | {title} More. | r | **proposed** |\n"
        f"| D-003 | d | {title} More. | r | **approved** (lead, d) |\n"
        f"| D-004 | d | An implementation note that mentions a row which authorises the final freeze. | r | **approved** (lead, d) |\n"
        f"| D-005 | d | {title} More. | r | **approved** as corrections (reviewer) |\n")
    assert [freeze_final.approved_by_lead(tmp_path, d) for d in ("D-001", "D-002", "D-003", "D-004", "D-005", "D-006", "D-")] == \
        [False, False, True, False, False, False, False]


def test_stale_and_uncovered_files_are_reported(frozen_mock):
    root, _, record = frozen_mock
    uncovered = freeze_final.stale_hashes(root, record)                        # the mock record lists none of the real scripts
    assert sorted(uncovered) == sorted(freeze_final.SCRIPTS)
    (root / "docs/MOCK_PROTOCOL.md").write_text("edited after the preview\n")
    (root / "src/dmf").mkdir()
    (root / "src/dmf/new_module.py").write_text("y = 2\n")
    stale = freeze_final.stale_hashes(root, record)
    assert "docs/MOCK_PROTOCOL.md" in stale and "src/dmf/new_module.py" in stale


def test_seal_and_stable_part(frozen_mock):
    _, _, record = frozen_mock
    sealed = protocol.seal(dict(record))
    assert freeze_final.seal_of(sealed) == sealed["record_sha256"]
    assert freeze_final.seal_of({**sealed, "feature_names": ["std", "mean"]}) != sealed["record_sha256"]
    later = {**sealed, "status": "other", "created": "later", "authorisation": {}, "reviewed_preview_sha256": "x"}
    assert freeze_final.stable_part(later) == freeze_final.stable_part(sealed)
    assert freeze_final.stable_part({**sealed, "analysis": {}}) != freeze_final.stable_part(sealed)


# ----------------------------------------------------------------------------- legacy audit script
def test_audit_script_drops_protected_fields_of_gpt2_and_of_locked_steps():
    gpt0, fields0 = audit_data.restrict("gpt0", mock_trace(1))
    gpt2, fields2 = audit_data.restrict("gpt2", mock_trace(2))
    assert fields0 == fields2 == {("patches", "position", "selected_candidate", "selected_patch")}
    assert all(set(gpt0[t]) == {"patches", "position", "selected_candidate", "selected_patch"} for t in dataset.DEV_STEPS)
    assert all(set(gpt0[t]) == {"patches"} for t in LOCKED)
    assert all(set(step) == {"patches"} for step in gpt2.values())
