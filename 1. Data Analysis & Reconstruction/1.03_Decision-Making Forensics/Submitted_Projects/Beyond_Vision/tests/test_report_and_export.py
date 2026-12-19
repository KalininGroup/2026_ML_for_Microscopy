"""The distributed (aggregate) report and the submission export. No label is read: the report tests use the
committed summary files, the export tests use the classification tables and fabricated content."""
import json

import pytest

import make_final_report as report
import make_submission_export as export
from dmf import io

ROOT = io.project_root()


def test_aggregate_sources_do_not_open_the_per_step_file(monkeypatch):
    monkeypatch.setattr(report, "PER_STEP", ROOT / "reports/this_file_does_not_exist.json")
    src = report.sources(aggregate=True)
    assert src["per_step"] is None
    with pytest.raises(SystemExit, match="--aggregate"):
        report.sources(aggregate=False)


def test_aggregate_mode_reproduces_the_committed_tables_exactly():
    src = report.sources(aggregate=True)
    assert report.markdown(src) == (ROOT / "reports/final_results.md").read_text()


def test_integrity_checks_pass_and_say_what_was_not_checked(monkeypatch):
    monkeypatch.setattr(report, "PER_STEP", ROOT / "reports/this_file_does_not_exist.json")
    checks = dict(report.integrity(report.sources(aggregate=True)))
    assert set(checks) == {"final freeze record", "gpt0/gpt1 freeze record", "raw data", "gpt0/gpt1 models", "reviewed preview",
                           "evaluation", "access log", "per-step file"}
    assert "not here" in checks["per-step file"] and "10 on held-out steps" in checks["access log"]
    if not (ROOT / "data").is_dir():
        assert checks["raw data"].startswith("not checked")


def test_every_final_figure_declares_what_it_needs():
    assert set(report.FIGURES) == set(report.FIGURE_NEEDS)
    assert sorted(n for n, need in report.FIGURE_NEEDS.items() if need == "aggregate") == [
        "final_contrasts_locked.png", "final_reward_functions.png", "final_transfer_locked.png"]


def test_export_never_contains_the_per_step_file_and_public_drops_imagery():
    tracked = ["README.md", "src/dmf/io.py", "reports/locked_eval.json", "reports/locked_eval_per_step.json", *export.CLASS]
    for profile in ("restricted", "public"):
        keep, dropped = export.classify(tracked, profile)
        assert "reports/locked_eval_per_step.json" in dropped and "reports/locked_eval_per_step.json" not in keep
        assert {"README.md", "src/dmf/io.py", "reports/locked_eval.json", "notebooks/final_report_aggregate.ipynb"} <= set(keep)
    keep, dropped = export.classify(tracked, "public")
    assert not [f for f in keep if export.CLASS.get(f) in (export.ORGANISER, export.IMAGERY, export.HELD_OUT)]
    assert {"notebooks/final_report.ipynb", "reports/figures/final_preference_maps.png", "llm_decision_making.ipynb"} <= set(dropped)
    keep, _ = export.classify(tracked, "restricted")
    assert "notebooks/final_report.ipynb" in keep and "1.3_README.md" in keep


def test_export_refuses_an_unclassified_image_or_notebook():
    with pytest.raises(SystemExit, match="classify"):
        export.classify(["reports/figures/new_figure.png"], "public")
    with pytest.raises(SystemExit, match="classify"):
        export.classify(["notebooks/scratch.ipynb"], "restricted")


def test_export_audit_blocks_labels_paths_and_secrets(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/ok.json").write_text(json.dumps({"hits": 6, "ci": [0.1, 0.37], "counts": list(range(20))}))
    assert export.audit(tmp_path, "0" * 64)["blocking"] == []
    (tmp_path / "reports/choices.json").write_text(json.dumps({"trace": {"y": [3, 19, 0] * 10}}))
    (tmp_path / "reports/steps.json").write_text(json.dumps({"place_of_selected": [1.5]}))
    (tmp_path / "notes.md").write_text("see /" + "Users/someone/project")          # split so this file itself passes the audit
    (tmp_path / "config.py").write_text("api_" + 'key = "abcdefghijklmnop"')        # split for the same reason
    (tmp_path / "trace.pkl").write_bytes(b"x")
    blocking = "\n".join(export.audit(tmp_path, "0" * 64)["blocking"])
    for expected in ("column of choices: reports/choices.json:/trace/y", "per-step content: reports/steps.json",
                     "local path in notes.md", "secret-like string: config.py", "forbidden file: trace.pkl"):
        assert expected in blocking


def test_public_readme_replaces_figures_that_are_left_out():
    text = "a\n![Preference maps](reports/figures/final_preference_maps.png)\n![Held-out accuracy](reports/figures/final_accuracy_locked.png)\n"
    out, n = export.public_readme(text, {"reports/figures/final_preference_maps.png": "x"})
    assert n == 1 and "final_accuracy_locked.png)" in out and "![Preference maps]" not in out and "not included in this copy" in out
