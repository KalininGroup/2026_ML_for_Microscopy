"""Task 33: the final video script, each scene with a figure and numbers from the JSON, per relation with it."""

import copy
import json
import re

import pytest

from find_it_measure_it.report import comparison, script
from find_it_measure_it.report.texts import num
from synthetic_report import numbers_not_in_json, three_samples


@pytest.fixture(scope="module")
def generated_text(tmp_path_factory):
    output = tmp_path_factory.mktemp("script")
    rels = three_samples(output)
    comparison.save(output)
    script.save(output)
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    return output, rels, c, (output / "script.md").read_text(encoding="utf-8")


def _scenes(text: str) -> dict[str, str]:
    parts = re.split(r"^## Scene: ", text, flags=re.M)[1:]
    return {p.split("\n", 1)[0]: p for p in parts}


def test_one_scene_per_criterion_each_with_an_existing_figure(generated_text):
    output, _, c, text = generated_text
    scenes = _scenes(text)
    assert [cr["name"] for cr in c["criteria"]] == list(scenes)[: len(c["criteria"])]
    for title, scene in scenes.items():
        figures = re.findall(r"`([^`]+\.png)`", scene.split("Narration:")[0])
        assert figures and all((output / f).is_file() for f in figures), title


def test_each_conclusion_is_narrated_with_value_interval_and_state_from_the_ledger(generated_text):
    _, rels, _, text = generated_text
    for a, r in rels.items():
        lines = [x for x in text.splitlines() if x.startswith(f"- {a}: ")]
        for e in r["ledger"]:
            interval = f", from {num(e['interval'][0])} to {num(e['interval'][1])}" if e["interval"] else ""
            excerpt = f"{e['conclusion']}, {num(e['value'])}{interval}, {e['state']}"
            assert any(excerpt in x for x in lines), (a, e["id"])


def test_each_not_applicable_is_narrated_with_the_reason(generated_text):
    _, rels, _, text = generated_text
    for a, r in rels.items():
        narrated = "\n".join(x for x in text.splitlines() if x.startswith(f"- {a}: "))
        for x in r["results"].values():
            assert all(f"not applicable, {ch}: {m}" in narrated for ch, m in x["not_applicable"].items())
        for s in r["outputs"]:
            if s["state"] != "value":
                assert all(f"{ch}: {m}" in narrated for ch, m in s["reasons"].items())


def test_numbers_filled_in_and_all_from_the_json(generated_text):
    output, rels, _, text = generated_text
    assert "no data" not in text and numbers_not_in_json(text, rels) == set()
    assert chr(0x2014) not in text and str(output) not in text


def test_scene_without_figure_stops(generated_text):
    _, _, c, _ = generated_text
    without = copy.deepcopy(c)
    for s in without["sections"]:
        for cell in s["samples"].values():
            cell["figures"] = []
    with pytest.raises(ValueError, match="has no figure"):
        script.scenes(without)
