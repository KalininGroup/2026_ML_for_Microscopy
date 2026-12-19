"""The comparison among the samples, assembled only from the three report.json and checked by relation with them."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
from markupsafe import escape

from find_it_measure_it import capabilities
from find_it_measure_it.cli import main
from find_it_measure_it.report import comparison, json_output
from find_it_measure_it.report.texts import num
from synthetic_report import numbers_not_in_json, visible_text, three_samples

TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def generated_text(tmp_path_factory):
    """The three synthetic samples and their comparison, generated once for the read-only tests."""
    output = tmp_path_factory.mktemp("comparison")
    rels = three_samples(output)
    docs = comparison.save(output)
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    return output, rels, docs, c, (output / "comparison.html").read_text(encoding="utf-8")


def _line(html: str, a: str, ident: str) -> str:
    """The only table row leading to conclusion `ident` of sample `a`."""
    lines = re.findall(rf'<tr><td>{a}</td><td><a href="{a}/report\.html#ev-{re.escape(ident)}">.*?</tr>', html)
    assert len(lines) == 1, (a, ident, len(lines))
    return lines[0]


def test_each_conclusion_once_with_value_state_and_interval_from_the_ledger(generated_text):
    _, rels, _, c, html = generated_text
    for a, r in rels.items():
        in_comparison = [e for s in c["sections"] if a in s["samples"] for e in s["samples"][a]["conclusions"]]
        assert len(in_comparison) == len(r["ledger"])
        assert {e["id"]: e for e in in_comparison} == {e["id"]: e for e in r["ledger"]}
        for e in r["ledger"]:
            line = _line(html, a, e["id"])
            interval = (
                f"{num(e['interval'][0])} to {num(e['interval'][1])}" if e["interval"] else "no published interval"
            )
            channels = ", ".join(sorted(e["contributions"])) or "none published"
            assert line.endswith(
                f'<td class="num">{escape(num(e["value"]))}</td><td class="num">{interval}</td>'
                f"<td>{escape(channels)}</td><td>{escape(e['state'])}</td>"
                f"<td>{escape(e['test'])}</td></tr>"
            )
    assert html.count("/report.html#ev-") == sum(len(r["ledger"]) for r in rels.values())


def test_confidence_by_channel_and_scale_equals_the_json(generated_text):
    _, rels, _, _, html = generated_text
    for field_name, empty in (
        ("by_channel", "no conclusion cites the channel"),
        ("by_scale", "no conclusion at this scale"),
    ):
        keys = sorted({k for r in rels.values() for k in r["capabilities"][field_name]})
        assert keys
        for k in keys:
            cells = [
                empty
                if r["capabilities"][field_name].get(k) is None
                else ", ".join(num(r["capabilities"][field_name][k][e]) for e in json_output.STATES)
                for r in rels.values()
            ]
            assert f"<tr><td>{escape(k)}</td>" + "".join(f"<td>{escape(x)}</td>" for x in cells) + "</tr>" in html
    text = visible_text(html)
    for a, r in rels.items():
        assert f"{a}, {num(r['capabilities']['without_contribution'])} of {num(len(r['ledger']))}" in text


def test_capabilities_md_writes_null_like_the_comparison(generated_text, tmp_path):
    output, *_ = generated_text
    for a in capabilities.SAMPLES:
        (tmp_path / a).mkdir()
        shutil.copyfile(output / a / "report.json", tmp_path / a / "report.json")
    m = capabilities.save(tmp_path)
    md = (tmp_path / "capabilities.md").read_text(encoding="utf-8")
    # the null: no conclusion of the sample cites the channel, which may exist there
    nulls = sum(v is None for col in m["by_channel"].values() for v in col.values())
    assert nulls > 0 and md.count(" no conclusion cites the channel |") == nulls and "without the channel" not in md


def test_each_sample_figure_once_on_the_page(generated_text):
    _, rels, _, c, html = generated_text
    figures = [f["svg"] for s in c["sections"] for cell in s["samples"].values() for f in cell["figures"]]
    assert len(figures) == sum(len(r["figures"]) for r in rels.values()) > 0
    assert all(html.count(f'<img src="{escape(f)}"') == 1 for f in figures)


def test_outputs_in_the_order_of_the_brief(generated_text):
    *_, c, html = generated_text
    names = [s.name for s in json_output.OUTPUTS]
    assert [s["name"] for s in c["capabilities"]["outputs"]] == names  # c comes re-read from comparison.json
    table = html[
        html.index("<h2>Expected outputs from the challenge statement</h2>") : html.index(
            "<h2>Conclusions by state</h2>"
        )
    ]
    assert re.findall(r"<tr><td>(.*?)</td>", table) == [str(escape(n)) for n in names]


def test_each_not_applicable_has_the_reason_from_the_json(generated_text):
    _, rels, _, c, html = generated_text
    from_json = {
        (a, k, ch, m) for a, r in rels.items() for k, x in r["results"].items() for ch, m in x["not_applicable"].items()
    }
    in_comparison = {
        (a, x["stage"], x["key"], x["reason"])
        for s in c["sections"]
        for a, cell in s["samples"].items()
        for x in cell["not_applicable"]
    }
    assert from_json and in_comparison == from_json
    text = visible_text(html)
    for a, _, ch, m in from_json:
        assert f"not applicable, {ch}: {m}" in text
    for r in rels.values():
        for s in r["outputs"]:
            if s["state"] != "value":
                assert all(f"{ch}: {m}" in text for ch, m in s["reasons"].items())


def test_no_number_outside_the_json_and_no_path_or_em_dash(generated_text):
    output, rels, _, _, html = generated_text
    assert numbers_not_in_json(visible_text(html), rels) == set()
    assert chr(0x2014) not in html and str(output) not in html and output.as_posix() not in html
    assert "<footer>Emergeware Technologies</footer>" in html


def test_generated_only_from_the_three_json(generated_text, tmp_path):
    output, _, docs, _, _ = generated_text
    for a in capabilities.SAMPLES:
        (tmp_path / a).mkdir()
        shutil.copyfile(output / a / "report.json", tmp_path / a / "report.json")
    assert comparison.save(tmp_path) == docs
    for name in ("comparison.json", "comparison.html"):
        assert (tmp_path / name).read_bytes() == (output / name).read_bytes()


def test_report_outside_the_schema_stops(generated_text, tmp_path):
    output, *_ = generated_text
    for a in capabilities.SAMPLES:
        (tmp_path / a).mkdir()
        shutil.copyfile(output / a / "report.json", tmp_path / a / "report.json")
    rel = json.loads((tmp_path / "wire" / "report.json").read_text(encoding="utf-8"))
    del rel["ledger"]
    (tmp_path / "wire" / "report.json").write_text(json.dumps(rel), encoding="utf-8")
    with pytest.raises(jsonschema.ValidationError):
        comparison.save(tmp_path)
    assert not (tmp_path / "comparison.json").exists()


def test_cli_deliver(tmp_path):
    assert main(["deliver", "--output", str(tmp_path)]) == 2
    three_samples(tmp_path)
    assert main(["deliver", "--output", str(tmp_path)]) == 0
    assert (tmp_path / "comparison.html").is_file()


PROGRAM = """
import sys
sys.path[:0] = [{tests_dir!r}, {root!r}]
from pathlib import Path
from synthetic_report import three_samples
from find_it_measure_it.report import comparison
output = Path(sys.argv[1])
three_samples(output)
comparison.save(output)
"""


@pytest.mark.slow
def test_two_runs_same_bytes(tmp_path):
    """Two interpreters, with different hash seeds: the same comparison, byte for byte."""
    code = PROGRAM.format(tests_dir=str(TESTS_DIR), root=str(TESTS_DIR.parent))
    for n in ("a", "b"):
        subprocess.run([sys.executable, "-E", "-c", code, str(tmp_path / n)], check=True)
    for name in ("comparison.json", "comparison.html"):
        ha, hb = (hashlib.sha256((tmp_path / n / name).read_bytes()).hexdigest() for n in ("a", "b"))
        assert ha == hb, name
