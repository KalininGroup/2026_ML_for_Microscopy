"""Append one traceable Valency influence per successful registration, once."""

import argparse
import json
from pathlib import Path

from mic3.provenance import ProvenanceRecord, export_markdown, log_provenance
from mic3.validator.locks import matrix


def append(directory):
    seals = matrix(directory)
    log = Path("provenance/provenance.jsonl")
    previous = log.read_text()
    for name, seal in seals.items():
        path = directory / (name + ".json")
        papers = {}
        for i, t in enumerate(json.loads(path.read_text())["turns"], 1):
            req, res = t["request"], t["result"]
            papers.update({p["id"]: p for p in res.get("papers", [])})
            if "hypothesis_id" not in res:
                continue
            tag = f"[Native {seal[:12]} {name} {res['hypothesis_id']}]"
            if tag in previous:
                continue
            p = papers[req["citation_id"]]
            url = "https://doi.org/" + p["doi"] if p.get("doi") else ""
            log_provenance(
                ProvenanceRecord(
                    question=tag + " " + req["title"],
                    citation=p["title"] + " [valency:" + p["id"] + "]",
                    passage=p["passage"][:500] or "(No abstract returned. Title only.)",
                    conditions=req["sampling_control"],
                    decision_changed=f"{path}, tool record {i}. Model rationale — "
                    + req["why"]
                    + " Registered prediction — "
                    + req["prediction"]
                    + " The prediction is the model’s own.",
                    source_url=url,
                )
            )
    export_markdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    append(p.parse_args().directory)
