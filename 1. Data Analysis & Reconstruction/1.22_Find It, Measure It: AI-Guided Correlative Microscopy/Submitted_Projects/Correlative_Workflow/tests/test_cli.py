import json

import pytest
from synthetic_report import synthetic_ctx

from find_it_measure_it import cli
from find_it_measure_it.cli import main
from find_it_measure_it.replay import NO_REPLAY_REASON


@pytest.mark.slow  # the entire brass workflow, with replay: minutes
def test_run_saves_scene(data, tmp_path):
    assert main(["run", "brass", "--data", str(data), "--output", str(tmp_path)]) == 0
    scene = json.loads((tmp_path / "brass" / "scene.json").read_text(encoding="utf-8"))
    assert scene["channels"]["se"]["shape"] == [1000, 1000] and scene["channels"]["bsd_ne"]["nan"] == 2246


def test_ask_out_of_vocabulary_stops_before_the_pipeline(tmp_path, capsys):
    # the data folder does not exist: if the workflow ran, the error would be another
    assert main(["ask", "brass", "make a coffee", "--data", str(tmp_path / "nada"), "--output", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("ask: ") and not (tmp_path / "brass").exists()


def test_replay_without_replay_stops_before_the_pipeline(tmp_path, capsys):
    # polymer and wire declare the reason; the data folder does not exist: if the workflow ran, the error would differ
    for sample in ("polymer", "wire"):
        assert main(["replay", sample, "--data", str(tmp_path / "nada"), "--output", str(tmp_path)]) == 2
        assert capsys.readouterr().err == f"replay: {NO_REPLAY_REASON}\n" and not (tmp_path / sample).exists()


def test_replay_prints_both_claims(tmp_path, capsys, monkeypatch):
    # the real brass workflow takes minutes and is in the milestone
    # here, only what the command prints from the context it receives
    monkeypatch.setattr(cli, "run", lambda sample, data, output, request: synthetic_ctx(sample, output))
    assert main(["replay", "brass", "--data", str(tmp_path), "--output", str(tmp_path)]) == 0
    a, b = capsys.readouterr().out.splitlines()[:2]
    assert a == (
        "replay: the recommended plan reaches the targets before the full raster, and with lower Brier: wins, probable"
    )
    assert b == "replay: the BSD order adds information: no winner, undecidable"


@pytest.mark.slow
def test_ask_answers_the_typed_request(data, tmp_path):
    text = "find Zn-rich regions with relief above 5 nm and recommend where to measure roughness in 30 min"
    assert main(["ask", "brass", text, "--data", str(data), "--output", str(tmp_path)]) == 0
    rel = json.loads((tmp_path / "brass" / "report.json").read_text(encoding="utf-8"))
    pl = rel["results"]["plan"]
    assert rel["request"] == text and pl["query"]["material"]["class_name"] == "Zn-rich"
    assert pl["query"]["budget_s"] == 1800.0
    assert pl["plan"] and all(e["cumulative_cost_s"] <= 1800.0 for e in pl["plan"])  # the budget cut
    # the replay proves the plan of the example request: with this query, the reason and the empty ledger
    rp = rel["results"]["replay"]
    assert rp["ledger"] == [] and "replay" in rp["not_applicable"]
