"""Solvers must not reach hidden state: a grep over solvers/ for the names the proxy cannot guard."""
import re
from pathlib import Path

FORBIDDEN = re.compile(r"truth|\bs\.sem\b|scene3d|Twin")


def test_solvers_do_not_mention_hidden_state():
    bad = []
    for p in (Path(__file__).resolve().parents[2] / "solvers").rglob("*.py"):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if FORBIDDEN.search(line):
                bad.append("%s:%d: %s" % (p.name, n, line.strip()))
    assert not bad, "\n".join(bad)
