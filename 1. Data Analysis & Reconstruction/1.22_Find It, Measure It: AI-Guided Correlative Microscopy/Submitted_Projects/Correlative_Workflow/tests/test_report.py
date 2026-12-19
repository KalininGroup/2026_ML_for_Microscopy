import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from find_it_measure_it import capabilities
from find_it_measure_it.cli import main
from find_it_measure_it.core import Evidence
from find_it_measure_it.report import report_stage, json_output, texts
from synthetic_report import synthetic_ctx

TESTS_DIR = Path(__file__).resolve().parent


def _report(tmp_path, sample="brass", change=None):
    ctx = synthetic_ctx(sample, tmp_path)
    if change:
        change(ctx.results)
    report_stage(ctx)
    folder = tmp_path / sample
    return folder, json.loads((folder / "report.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def brass(tmp_path_factory):
    """The synthetic brass report, generated once for tests that only read."""
    return _report(tmp_path_factory.mktemp("rel"))


def test_to_json_one_rule_per_type():
    ev = Evidence("c", np.float64(0.5), (np.float64(0.1), 0.9), {"a": np.float32(1.0)}, 0.1, "t", "probable")
    assert json_output.to_json(ev, "x") == {
        "conclusion": "c",
        "value": 0.5,
        "interval": [0.1, 0.9],
        "contributions": {"a": 1.0},
        "scale_um": 0.1,
        "test": "t",
        "state": "probable",
    }
    assert json_output.to_json({"A": np.eye(2, 3), "n": np.int64(3), "b": np.bool_(True), "v": np.nan}, "x") == {
        "A": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "n": 3,
        "b": True,
        "v": None,
    }
    assert json_output.to_json(np.zeros((9, 9)), "x") == {"shape": [9, 9], "kind": "float64"}
    with pytest.raises(ValueError, match=r"x\.k\[1\]"):
        json_output.to_json({"k": [0.0, np.inf]}, "x")
    with pytest.raises(TypeError, match="key"):
        json_output.to_json({("a", "b"): 1}, "x")
    with pytest.raises(TypeError, match="conversion rule"):
        json_output.to_json({"k": object()}, "x")


def test_json_passes_the_schema_and_the_outputs_exist(brass):
    folder, rel = brass
    json_output.validate(rel)
    for name in ("report.html", "proof.md", "script.md"):
        assert (folder / name).stat().st_size > 0
    assert {f["name"] for f in rel["figures"]} == {
        "states",
        "materials",
        "state",
        "features",
        "geometry",
        "plan",
        "contrast",
    }
    for f in rel["figures"]:
        assert (folder / f["png"]).stat().st_size > 0 and (folder / f["svg"]).stat().st_size > 0


def test_schema_rejects_incomplete_evidence(brass):
    rel = json.loads(json.dumps(brass[1]))
    rel["ledger"][0]["state"] = "certain"
    with pytest.raises(jsonschema.ValidationError):
        json_output.validate(rel)


def test_each_output_has_a_value_or_a_reason(brass):
    _, rel = brass
    outputs = {s["name"]: s for s in rel["outputs"]}
    assert len(outputs) == 10
    assert outputs["mechanical response"] == {
        "name": "mechanical response",
        "origin": 'PDF, "Measurement Workflow", step 5',
        "state": "not applicable",
        "reasons": {"mechanics": "the brass configuration has no mechanical channel"},
    }
    assert outputs["geometry from BSD compared to AFM"]["ref"] == "results.geometry.bands"
    assert outputs["composition and relief contrast"]["caveats"] == {"composition itself": "σ1 of 0.56 px, below 1 px"}
    assert outputs["depth and RMS of features, with interval"]["ref"] == "results.feature_relief.features"
    # 4 of the 11 synthetic conclusions (registration, features, and the two from replay) do not publish per-channel
    # contribution
    assert outputs["channels that support each conclusion"]["fraction"] == pytest.approx(7 / 11)


@pytest.mark.parametrize("reasons", [{}, {"band 0.0279 to 0.111 µm": "σ1 of 0.63 px, below 1 px"}])
def test_output_without_value_and_without_its_reason_is_an_error(tmp_path, reasons):
    """A reason from something else does not justify the lack: the output names the not_applicable key that
    justifies it."""

    def swap_reason(res):
        res["state"]["not_applicable"] = reasons

    with pytest.raises(ValueError, match="state.*mechanics"):
        _report(tmp_path, change=swap_reason)


@pytest.mark.parametrize(
    "change, msg",
    [
        (lambda r: r["registration"].pop("not_applicable"), "registration"),
        (lambda r: r["features"].pop("ledger"), "features"),
        (lambda r: r.pop("plan"), "plan"),
        (lambda r: r.update(extra_stage={"ledger": [], "not_applicable": {}}), "without a report section"),
    ],
)
def test_stage_outside_the_contract_is_an_error(tmp_path, change, msg):
    with pytest.raises(KeyError, match=msg):
        _report(tmp_path, change=change)


def test_every_conclusion_traceable_to_the_ledger(brass):
    folder, rel = brass
    ids = [e["id"] for e in rel["ledger"]]
    in_sections = [i for s in rel["sections"] for i in s["conclusions"]]
    assert sorted(in_sections) == sorted(ids) and len(set(ids)) == len(ids)
    html = (folder / "report.html").read_text(encoding="utf-8")
    assert sorted(re.findall(r'data-id="([^"]+)"', html)) == sorted(ids)
    assert set(re.findall(r'href="#ev-([^"]+)"', html)) == set(ids)
    proof = (folder / "proof.md").read_text(encoding="utf-8")
    assert sorted(re.findall(r"^### ([a-z_]+\.\d+):", proof, re.M)) == sorted(ids)
    for c in rel["criteria"]:
        assert all(f'id="section-{s}"' in html for s in c["sections"])


def test_texts_are_a_function_of_the_reloaded_json(brass):
    folder, rel = brass
    for name, text in texts.render(rel).items():
        assert (folder / name).read_text(encoding="utf-8") == text


def test_no_time_or_absolute_path_and_footer(brass):
    folder, _ = brass
    root = folder.parent
    for name in ("report.json", "report.html", "proof.md", "script.md", "figures/states.svg"):
        t = (folder / name).read_text(encoding="utf-8")
        assert str(root) not in t and root.as_posix() not in t
        assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", t), name
        assert "\u2014" not in t, name  # the em dash
    assert "<footer>Emergeware Technologies</footer>" in (folder / "report.html").read_text(encoding="utf-8")


def test_text_numbers_by_format_number_and_escaping_only_in_html(brass):
    assert [texts.num(v) for v in (0.0279, 2, 15.929, -0.88985, 0.0, None, "saved")] == [
        "0.0279",
        "2",
        "15.9",
        "-0.890",
        "0",
        "no data",
        "saved",
    ]
    folder, _ = brass
    assert "&lt;lower limit&gt; &amp; edge" in (folder / "report.html").read_text(encoding="utf-8")
    assert "<lower limit> & edge" in (folder / "proof.md").read_text(encoding="utf-8")
    assert "value 1.08," in (folder / "proof.md").read_text(encoding="utf-8")


PROGRAM = """
import sys
sys.path[:0] = [{tests_dir!r}, {root!r}]
from pathlib import Path
from synthetic_report import synthetic_ctx
from find_it_measure_it.report import report_stage
report_stage(synthetic_ctx("brass", Path(sys.argv[1])))
"""


@pytest.mark.slow
def test_two_runs_same_bytes(tmp_path):
    """Two interpreters with different hash seeds: same JSON, same texts, same figures."""
    code = PROGRAM.format(tests_dir=str(TESTS_DIR), root=str(TESTS_DIR.parent))
    for n in ("a", "b"):
        subprocess.run([sys.executable, "-E", "-c", code, str(tmp_path / n)], check=True)
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert len(files) == 4 + 2 * 7
    for p in files:
        ha, hb = (hashlib.sha256((tmp_path / n / p).read_bytes()).hexdigest() for n in ("a", "b"))
        assert ha == hb, p


def test_capabilities_of_the_three_samples(tmp_path):
    assert main(["capabilities", "--output", str(tmp_path)]) == 2
    for a in capabilities.SAMPLES:
        _report(tmp_path, a)
    assert main(["capabilities", "--output", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "capabilities.json").read_text(encoding="utf-8"))
    assert m["samples"] == ["brass", "polymer", "wire"]
    # reread from file: outputs in the order of the challenge statement, and the capabilities.md table in the same order
    names = [s.name for s in json_output.OUTPUTS]
    assert [s["name"] for s in m["outputs"]] == names and len(names) == 10
    lines = (tmp_path / "capabilities.md").read_text(encoding="utf-8").split("## Confidence by channel")[0].splitlines()
    assert [n for l in lines for n in names if l.startswith(f"| {n} |")] == names
    assert m["by_channel"]["eds_cube"]["wire"] == {"established": 0, "probable": 4, "undecidable": 0, "hypothesis": 0}
    assert m["without_contribution"]["brass"] == [4, 11]  # the two from replay have no channel
    md = (tmp_path / "capabilities.md").read_text(encoding="utf-8")
    assert "not applicable: the brass configuration has no mechanical channel" in md and str(tmp_path) not in md
