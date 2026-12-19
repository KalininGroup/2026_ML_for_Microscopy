"""Final justified proof: each claim from the three samples with evidence, test, uncertainty and state."""

import json
from pathlib import Path

from find_it_measure_it.report.texts import ENVIRONMENT

TITLE = "Evidence behind the conclusions"


def save(output: Path) -> list[dict]:
    """Writes proof.md to output based on the reread comparison.json: one block per ledger entry and one per reason."""
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    (output / "proof.md").write_text(
        ENVIRONMENT.get_template("final_proof.md.j2").render(c=c, title=TITLE), encoding="utf-8"
    )
    return [{"file": "proof.md", "title": TITLE}]
