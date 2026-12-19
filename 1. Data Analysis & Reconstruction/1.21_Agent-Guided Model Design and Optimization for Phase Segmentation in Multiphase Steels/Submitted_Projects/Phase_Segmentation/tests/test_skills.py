"""T7 skills: the manifest names every skill file, the on-demand triggers, and no skill names a menu value."""

import json
import os
import re

from mh3.agent.loop import SKILLS
from mh3.agent.skills_wiring import check_skills, due_skills, load_manifest
from mh3.config import SEARCH_SPACE


def _skill_files(skills_dir=SKILLS):
    return sorted(f for f in os.listdir(skills_dir) if f.endswith(".md") and f != "README.md")


def test_manifest_matches_files():
    assert check_skills(load_manifest(SKILLS), SKILLS) == []


def test_unwired_skill_is_reported(tmp_path):
    for name in _skill_files():
        (tmp_path / name).write_text("text", encoding="utf-8")
    (tmp_path / "README.md").write_text("not a skill", encoding="utf-8")
    (tmp_path / "x.md").write_text("an extra skill", encoding="utf-8")
    manifest = load_manifest(SKILLS)
    problems = check_skills(manifest, str(tmp_path))
    assert len(problems) == 1 and "x.md" in problems[0]
    (tmp_path / "x.md").unlink()
    (tmp_path / "critic.md").unlink()
    problems = check_skills(manifest, str(tmp_path))
    assert len(problems) == 1 and "critic.md" in problems[0]


def _row(status="ok", verdict="confirmed"):
    if status != "ok":
        return {"status": "failed", "decision": "failed", "verdict": None}
    return {"status": "ok", "decision": "revert", "verdict": {"verdict": verdict, "metric": "iou_martensite"}}


def test_due_skills_triggers():
    assert due_skills([_row()], tries=3) == ["read-error-map"]
    assert due_skills([_row("failed")], tries=3) == ["failed-run"]
    two = [_row(verdict="inconclusive"), _row(verdict="inconclusive")]
    assert "stuck" in due_skills(two, tries=4)
    assert "stuck" not in due_skills(two, tries=3)  # one run left: the last-run rule instead
    assert "last-try" in due_skills([_row()], tries=2)
    assert due_skills([], tries=4) == []
    # a failed run between two runs without gain does not break the pair; names come in manifest order
    mixed = [_row(verdict="refuted"), _row("failed"), _row(verdict="inconclusive")]
    assert due_skills(mixed, tries=5) == ["read-error-map", "stuck"]
    assert due_skills([_row(verdict="refuted"), _row(verdict="confirmed")], tries=5) == ["read-error-map"]


# Every way an author could write a menu value. Floats also in their short and e forms (0.001, 1e-3, 1e-03).
def _menu_strings():
    out = set()
    for options in SEARCH_SPACE.values():
        for v in options:
            if isinstance(v, str):
                if v != "none":
                    out.add(v.lower())
            elif isinstance(v, float):
                mant, exp = f"{v:.0e}".split("e")
                out |= {str(v), f"{v:g}", f"{v:.0e}", f"{mant}e{int(exp)}"}
            else:
                out.add(str(v))
    return out


def _menu_hits(text):
    # The only exemption: list numbering at the start of a line ("1. **Observe.**") is not a menu value,
    # so it is cut before the check. A bare 1, 2 or 4 anywhere else still counts.
    text = re.sub(r"(?m)^[ \t]*\d+\.(?=[ \t])", "", text.lower())
    hits = []
    for s in sorted(_menu_strings()):
        # whole words: no letter, digit, _ or . before it; no letter, digit or _ after it, and no ".5" after a number
        if re.search(r"(?<![\w.])" + re.escape(s) + r"(?![\w]|\.\d)", text):
            hits.append(s)
    return hits


def test_menu_value_check_catches_written_forms():
    assert {"0.001", "1e-3", "1e-03", "0.0003", "3e-4", "0.0001", "1e-4", "unetplusplus", "focal+dice", "closing",
            "ce", "fpn", "1", "2", "4", "256", "512"} <= _menu_strings()
    assert "none" not in _menu_strings()
    assert _menu_hits("Try LR 1E-3 with Focal+Dice.") == ["1e-3", "focal+dice"]
    assert _menu_hits("a weight of 2.") == ["2"]
    assert _menu_hits("1. **Observe.** Read the state.\n  2. Explain it.") == []
    assert _menu_hits("U-Net, a scale of 1.5, 0.12 and 10 runs") == []


def test_skills_name_no_menu_values():
    files = _skill_files()
    assert {"propose.md", "research.md", "critic.md", "analyse.md"} <= set(files)
    found = {}
    for name in files:
        with open(os.path.join(SKILLS, name), encoding="utf-8") as fh:
            hits = _menu_hits(fh.read())
        if hits:
            found[name] = hits
    assert found == {}


# How a person writes the menu options in prose, which the option strings above miss ("U-Net++", "focal loss").
# Matched at the start of a word (so "flip" also catches "flips"), case-insensitive. "scale" alone is plain
# English, so only "scale aug" counts.
MENU_WORDS = ["u-net", "unet", "focal", "dice", "cross-entropy", "cross entropy", "resnet", "efficientnet", "fpn",
              "brightness", "flip", "closing", "scale aug"]


def _word_hits(text):
    return [w for w in MENU_WORDS if re.search(r"(?<!\w)" + re.escape(w), text, re.IGNORECASE)]


def _skills_with_menu_words(skills_dir):
    found = {}
    for name in _skill_files(skills_dir):
        with open(os.path.join(skills_dir, name), encoding="utf-8") as fh:
            if hits := _word_hits(fh.read()):
                found[name] = hits
    return found


def test_skills_name_no_menu_words(tmp_path):
    assert _skills_with_menu_words(SKILLS) == {}
    # the check catches a skill that names options the way a person writes them (scratch copy, not the repo)
    import shutil
    scratch = tmp_path / "skills"
    shutil.copytree(SKILLS, scratch)
    (scratch / "scratch.md").write_text("Try U-Net++ with focal loss, then a scale augmentation.", encoding="utf-8")
    assert _skills_with_menu_words(str(scratch)) == {"scratch.md": ["u-net", "focal", "scale aug"]}
    assert _word_hits("Scale the gain to the budget. Close the gap.") == []


def test_v2_loop_refuses_broken_wiring(tmp_path):
    import shutil

    import pytest
    pytest.importorskip("langchain")
    from mh3.agent.loop_v2 import AgentLoopV2
    skills = tmp_path / "skills"
    shutil.copytree(SKILLS, skills)
    (skills / "x.md").write_text("an extra skill", encoding="utf-8")
    with pytest.raises(RuntimeError, match="x.md"):
        AgentLoopV2("B2", runner=lambda *a, **k: None, results_dir=str(tmp_path / "res"),
                    summary_path=str(tmp_path / "none.json"), skills_dir=str(skills), log=lambda *a: None)
    (skills / "x.md").unlink()
    loop = AgentLoopV2("B2", runner=lambda *a, **k: None, results_dir=str(tmp_path / "res"),
                       summary_path=str(tmp_path / "none.json"), skills_dir=str(skills), log=lambda *a: None)
    assert len(loop._skills("main")) == len(load_manifest(SKILLS)["always"]["main"])
    assert loop.skills_missing == set()


def test_manifest_shape():
    m = load_manifest(SKILLS)
    assert set(m["always"]) == {"main", "researcher", "analyst", "critic"}
    assert m["on_demand"] == {"read-error-map": "run_ok", "failed-run": "run_failed", "stuck": "two_without_gain",
                              "last-try": "one_run_left"}
    assert json.dumps(m)  # plain JSON


def _read_skill(name):
    with open(os.path.join(SKILLS, f"{name}.md"), encoding="utf-8") as fh:
        return fh.read()


def test_research_skill_rules_present():
    text = _read_skill("research")
    for phrase in ("method question", "error question", "Table", "ask_researcher", "section=\"Table",
                   "If you are the main agent", "If you are the researcher", "notes"):
        assert phrase in text, phrase


# Loop v3: the main agent reaches the literature only through ask_researcher (Task 5).
MAIN_LACKS = ("search_papers", "read_paper")


def _blocks_naming_missing_tools(text):
    """Blocks (split at blank lines) that name a tool main does not have and do not name the researcher.

    The "Role: ..." clause of the header is cut first: it names the researcher for every skill of both roles."""
    text = re.sub(r"(?m)^Role:[^.]*\.", "", text)
    return [b.strip() for b in re.split(r"\n[ \t]*\n", text)
            if any(t in b for t in MAIN_LACKS) and "researcher" not in b.lower()]


def test_main_skills_send_literature_through_researcher():
    for name in load_manifest(SKILLS)["always"]["main"]:
        assert _blocks_naming_missing_tools(_read_skill(name)) == [], name
    assert _blocks_naming_missing_tools("Role: main, researcher. Use when: you call `read_paper`.\n\nMore.")
