"""Comparison between samples: a single aggregation assembled from the three report.json files."""

import json
from pathlib import Path

from find_it_measure_it import capabilities
from find_it_measure_it.report import json_output
from find_it_measure_it.report.texts import ENVIRONMENT

VERSION = 1
TITLE = "Comparison of the samples"


def read(output: Path) -> dict[str, dict]:
    """The three report.json files from output/<sample>/, each validated by the report schema."""
    rels = {}
    for a in capabilities.SAMPLES:
        rels[a] = json.loads((output / a / "report.json").read_text(encoding="utf-8"))
        json_output.validate(rels[a])
    return rels


def _cell(rel: dict, section: dict, sample: str) -> dict:
    """A section of a sample: the complete conclusions from the ledger, the reasons for its stages, and its figures."""
    ledger = {e["id"]: e for e in rel["ledger"]}
    return {
        "conclusions": [ledger[i] for i in section["conclusions"]],
        "not_applicable": [
            {"stage": k, "key": c, "reason": m}
            for k in section["stages"]
            for c, m in rel["results"][k]["not_applicable"].items()
        ],
        "figures": [
            {"png": f"{sample}/{f['png']}", "svg": f"{sample}/{f['svg']}", "caption": f["caption"]}
            for f in rel["figures"]
            if f["section"] == section["name"]
        ],
    }


def build(rels: dict[str, dict]) -> dict:
    """Only the fields fixed by the schema; no new state: each row comes from the ledger or a reason."""
    sections = []
    for name, title in json_output.TITLES.items():
        cells = {a: _cell(r, s, a) for a, r in rels.items() for s in r["sections"] if s["name"] == name}
        sections.append(
            {
                "name": name,
                "title": title,
                "criteria": [c for c, ss in json_output.CRITERIA if name in ss],
                "samples": cells,
            }
        )
    return {
        "version": VERSION,
        "title": TITLE,
        "samples": list(rels),
        "requests": {a: r["request"] for a, r in rels.items()},
        "findings": {a: r["findings"] for a, r in rels.items()},
        "by_state": {a: r["summary"]["by_state"] for a, r in rels.items()},
        "criteria": [{"name": c, "sections": list(ss)} for c, ss in json_output.CRITERIA],
        "sections": sections,
        "capabilities": capabilities.matrix(rels),
    }


def save(output: Path) -> list[dict]:
    """Writes comparison.json, reads it back and writes comparison.html from the reread data;
    returns the documents for the index."""
    (output / "comparison.json").write_text(json_output.text(build(read(output))), encoding="utf-8")
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    (output / "comparison.html").write_text(
        ENVIRONMENT.get_template("comparison.html.j2").render(c=c), encoding="utf-8"
    )
    return [{"file": "comparison.html", "title": TITLE}]
