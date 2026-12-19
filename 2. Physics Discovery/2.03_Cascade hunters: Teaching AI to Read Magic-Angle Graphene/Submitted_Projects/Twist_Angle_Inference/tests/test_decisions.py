"""The decision log is part of the deliverable, so it is tested like code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from decisions_gate import check


def test_decision_log_passes_its_gate():
    assert check() == []


def test_gate_catches_a_missing_if_wrong():
    bad = "## D-001 — x\n*2026-12-15 · S · active*\n\n**Decision.** a\n\n**Why.** b\n"
    assert any("If wrong" in e for e in check(bad))


def test_gate_catches_a_dangling_supersede():
    bad = ("## D-001 — x\n*2026-12-15 · S · superseded by D-009*\n\n"
           "**Decision.** a\n\n**Why.** b\n\n**If wrong.** c\n")
    assert any("does not exist" in e for e in check(bad))


def test_lab_log_passes_its_gate():
    from log_gate import check as log_check
    assert log_check() == []


def test_log_gate_requires_a_command():
    bad = "## 2026-12-15 — 1. x\n\n**Metrics.** near 1.00\n"
    from log_gate import check as log_check
    assert any("Command" in e for e in log_check(bad))


def test_log_gate_rejects_a_bare_todo():
    bad = "## 2026-12-15 — 1. x\n\n**Command.** y\n\n**Metrics.** TODO\n"
    from log_gate import check as log_check
    assert any("TODO" in e for e in log_check(bad))
