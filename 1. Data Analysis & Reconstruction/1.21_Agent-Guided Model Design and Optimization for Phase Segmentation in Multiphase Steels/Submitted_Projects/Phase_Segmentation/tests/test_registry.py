"""The version registry (harness/registry/) records harness v3.0.0 before its first run. Offline, reads files only."""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REG = REPO / "harness" / "registry"
V3 = REG / "versions" / "v3.0.0"
PLAN = REPO / "docs" / "superpowers" / "plans" / "2026-12-18-harness-v3.md"


def plan_letters():
    """The letter that starts each item of the plan's "Decisions" paragraph (items are split by " · ");
    a range like G1–G4 counts each letter."""
    text = PLAN.read_text(encoding="utf-8")
    para = text.split("## Decisions", 1)[1].split("\n## ", 1)[0].split("\n\n", 1)[1]
    out = []
    for item in para.split(" · "):
        a, b = re.match(r"\s*([A-H]\d)(?:[–-]([A-H]\d))?\b", item).groups()
        out += [f"{a[0]}{i}" for i in range(int(a[1]), int(b[1]) + 1)] if b else [a]
    return out


def test_v3_record_exists():
    for f in ("config.json", "changes-from-v1.2.1.json", "prompts/system_main.txt"):
        assert (V3 / f).is_file(), f


def test_v3_config_is_loop_v2():
    cfg = json.loads((V3 / "config.json").read_text(encoding="utf-8"))
    assert cfg["id"] == "v3.0.0" and cfg["loop"] == "v2"
    roles = cfg["components"]["roles"]
    assert set(roles) == {"main", "researcher", "critic", "analyst"}
    assert not cfg["components"].get("tool_read_errors")


def test_changes_name_every_decision_letter_once():
    letters = plan_letters()
    assert len(letters) == len(set(letters)) and "H2" not in letters
    changes = json.loads((V3 / "changes-from-v1.2.1.json").read_text(encoding="utf-8"))
    got = [c["letter"] for c in changes]
    assert sorted(got) == sorted(letters)
    kinds = {"harness structure", "configuration", "logging or fix", "environment", "docs", "tests"}
    assert all(c["category"] in kinds and c["what"] and c["tasks"] and c["files"] for c in changes)


def test_index_lists_v3_with_runs_pending():
    index = json.loads((REG / "index.json").read_text(encoding="utf-8"))
    assert index["versions"]["v3.0.0"]["dir"] == "versions/v3.0.0"
    assert index["versions"]["v3.0.0"]["status"].startswith("registered, runs pending")
    assert {a["id"] for a in index["agents"] if a["version"] == "v3.0.0"} == {"B2@v3.0.0", "B3@v3.0.0"}
    assert '"v3.0.0":{"config"' in (REG / "bundle.js").read_text(encoding="utf-8")
