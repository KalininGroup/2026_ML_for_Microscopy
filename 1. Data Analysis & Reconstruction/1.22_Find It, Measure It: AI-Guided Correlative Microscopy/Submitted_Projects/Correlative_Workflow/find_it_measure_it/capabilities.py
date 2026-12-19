"""Capability matrix: each output and the confidence per channel and per scale for the three samples,
from report.json."""

import json
from pathlib import Path

from find_it_measure_it.report import json_output
from find_it_measure_it.report.texts import ENVIRONMENT

SAMPLES = ("brass", "polymer", "wire")


def matrix(rels: dict[str, dict]) -> dict:
    """One column per sample. Null: no conclusion from the sample mentions the channel (which may exist there), or falls
    on the scale. Outputs go in a list, in the order of the challenge statement
    (json_output.OUTPUTS): saving sorts the keys of every
    dictionary, and a dictionary by name would come back from rereading in alphabetical order."""
    by_name = {a: {s["name"]: s for s in rels[a]["outputs"]} for a in SAMPLES}
    outputs = [
        {
            "name": s.name,
            "samples": {
                a: (
                    {"state": "value", "ref": x["ref"]}
                    if x["state"] == "value"
                    else {"state": x["state"], "reasons": x["reasons"]}
                )
                for a in SAMPLES
                for x in [by_name[a][s.name]]
            },
        }
        for s in json_output.OUTPUTS
    ]
    cap = {a: rels[a]["capabilities"] for a in SAMPLES}
    keys = {k: sorted({c for a in SAMPLES for c in cap[a][k]}) for k in ("by_channel", "by_scale")}
    return {
        "samples": list(SAMPLES),
        "outputs": outputs,
        **{k: {c: {a: cap[a][k].get(c) for a in SAMPLES} for c in keys[k]} for k in keys},
        "without_contribution": {a: [cap[a]["without_contribution"], len(rels[a]["ledger"])] for a in SAMPLES},
        "states": list(json_output.STATES),
    }


def save(output: Path) -> dict:
    """Reads output/<sample>/report.json from the three samples and writes capabilities.json and capabilities.md
    to output/."""
    rels = {a: json.loads((output / a / "report.json").read_text(encoding="utf-8")) for a in SAMPLES}
    m = matrix(rels)
    (output / "capabilities.json").write_text(json_output.text(m), encoding="utf-8")
    (output / "capabilities.md").write_text(
        ENVIRONMENT.get_template("capabilities.md.j2").render(m=m), encoding="utf-8"
    )
    return m
