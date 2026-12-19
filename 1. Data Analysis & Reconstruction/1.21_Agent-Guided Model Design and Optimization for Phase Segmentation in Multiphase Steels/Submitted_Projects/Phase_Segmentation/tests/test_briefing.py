"""The briefing's section "What each option does" is generated from code by scripts/menu_facts.py.

These tests run on the CPU and build the nine menu models without a download.
"""

import json
import os
import re
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import menu_facts  # noqa: E402
from mh3 import train  # noqa: E402

BRIEFING = os.path.join(REPO, "docs", "briefing", "briefing.md")
# The section says what an option does, never its effect on the score, and never ranks options.
BANNED = ("better", "best", "worse", "worst", "help", "helps", "improve", "improves", "recommend",
          "recommended", "should", "prefer", "good", "bad", "strong", "weak", "stable")


def test_briefing_menu_facts_current():
    section = menu_facts.main(platform="split_v2")
    with open(BRIEFING, encoding="utf-8") as fh:
        briefing = fh.read()
    assert section.strip() in briefing, "briefing.md is stale: run scripts/menu_facts.py --platform split_v2 --write"
    assert briefing.count(menu_facts.START) == 1 and briefing.count(menu_facts.END) == 1
    found = sorted({w.lower() for w in re.findall(r"\b(" + "|".join(BANNED) + r")\b", section, re.IGNORECASE)})
    assert not found, f"ranking or effect words in the menu facts: {found}"
    assert "—" not in section and "–" not in section, "no dashes as punctuation in agent text"


def test_menu_facts_with_speed_table(tmp_path):
    table = {"device": "Fixture GPU X1", "epochs_per_budget": {"unet|resnet34|512": 265, "fpn|resnet18|256": 1234}}
    path = tmp_path / "speed_table.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    section = menu_facts.main(platform="split_v2", speed_table=str(path))
    assert "Fixture GPU X1" in section
    assert "265" in section and "1234" in section
    assert menu_facts.NOT_MEASURED not in section


def test_menu_facts_without_speed_table(tmp_path):
    section = menu_facts.main(platform="split_v2", speed_table=str(tmp_path / "missing.json"))
    assert menu_facts.NOT_MEASURED in section
    assert "| crop 256 |" not in section


def test_menu_facts_numbers_come_from_code(monkeypatch, tmp_path):
    # A number typed into the script by hand would not follow a change in train.py.
    before = menu_facts.source_hash()
    monkeypatch.setattr(train, "FOCAL_GAMMA", 3.5)
    monkeypatch.setattr(train, "DICE_WEIGHT", 0.25)

    def closing(mask, k=7):
        return mask

    monkeypatch.setattr(train, "closing", closing)
    section = menu_facts.main(platform="split_v2", speed_table=str(tmp_path / "missing.json"))
    assert "(1 − p)^3.5" in section
    assert "0.25 × the Dice loss" in section
    assert "7 × 7" in section and "3 × 3" not in section
    # an edit of a described function changes the source hash, so the briefing goes stale
    assert menu_facts.source_hash() != before and before not in section
    # the brightness limit in the section is the one of the transform object train.py builds
    rbc = [t for t in train.build_augment({"crop": 512, "augment": "flips+brightness"}).transforms
           if type(t).__name__ == "RandomBrightnessContrast"][0]
    assert f"{menu_facts.num(rbc.brightness_limit[1])} times" in section
