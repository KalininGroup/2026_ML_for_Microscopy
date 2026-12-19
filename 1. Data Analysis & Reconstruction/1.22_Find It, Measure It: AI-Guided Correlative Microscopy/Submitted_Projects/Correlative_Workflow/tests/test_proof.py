"""Tests for the final proof: every ledger claim with evidence, test, uncertainty and state, tied to the JSON."""

import re

import pytest

from find_it_measure_it.report import comparison, json_output, proof
from find_it_measure_it.report.texts import num
from synthetic_report import numbers_not_in_json, three_samples


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    output = tmp_path_factory.mktemp("proof")
    rels = three_samples(output)
    comparison.save(output)
    docs = proof.save(output)
    return output, rels, docs, (output / "proof.md").read_text(encoding="utf-8")


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    """Each `### title` block of the proof and its item lines, up to the next title."""
    parts = re.split(r"^### ", text, flags=re.M)[1:]
    return [(p.split("\n", 1)[0], [x for x in p.split("\n")[1:] if x.startswith("- ")]) for p in parts]


def test_each_claim_has_evidence_test_uncertainty_and_state_from_the_ledger(generated):
    _, rels, docs, text = generated
    assert docs == [{"file": "proof.md", "title": proof.TITLE}]
    blocks = dict(_blocks(text))
    for a, r in rels.items():
        for e in r["ledger"]:
            channels = (
                ", ".join(f"{k} ({num(v)})" for k, v in sorted(e["contributions"].items()))
                or "no published per-channel contribution"
            )
            uncertainty = (
                f"from {num(e['interval'][0])} to {num(e['interval'][1])}" if e["interval"] else "no published interval"
            )
            assert blocks[f"{e['conclusion']} ({a}:{e['id']})"] == [
                f"- evidence: value {num(e['value'])}, on the scale of {num(e['scale_um'])} µm; channels: {channels}",
                f"- test: {e['test']}",
                f"- uncertainty: {uncertainty}",
                f"- state: {e['state']}",
            ]


def test_each_not_applicable_has_the_reason_and_nothing_beyond_the_ledger(generated):
    _, rels, _, text = generated
    blocks = _blocks(text)
    reasons = [
        (a, k, ch, m) for a, r in rels.items() for k, x in r["results"].items() for ch, m in x["not_applicable"].items()
    ]
    for a, k, ch, m in reasons:
        assert dict(blocks)[f"Not applicable: {ch} ({a}:{k})"] == [f"- reason: {m}"]
    titles = [t for t, _ in blocks]
    assert len(titles) == len(set(titles)) == sum(len(r["ledger"]) for r in rels.values()) + len(reasons)


def test_outputs_in_the_order_of_the_brief(generated):
    _, rels, _, text = generated
    table = text[
        text.index("## Expected outputs from the challenge statement") : text.index(
            "## Contradictions with the metadata"
        )
    ]
    lines = [[x.strip() for x in ln.strip("|").split(" | ")] for ln in table.split("\n") if ln.startswith("| ")]
    assert lines[0] == ["output", *rels]
    assert [ln[0] for ln in lines[1:]] == [s.name for s in json_output.OUTPUTS]
    for name, *cells in lines[1:]:
        for r, cell in zip(rels.values(), cells, strict=True):
            s = next(x for x in r["outputs"] if x["name"] == name)
            assert cell == (
                "value"
                if s["state"] == "value"
                else "not applicable: " + "; ".join(f"{k}: {m}" for k, m in sorted(s["reasons"].items()))
            )


def test_no_number_outside_the_json_and_no_path_or_em_dash(generated):
    output, rels, _, text = generated
    assert numbers_not_in_json(text, rels) == set()
    assert "no data" not in text and chr(0x2014) not in text and str(output) not in text
