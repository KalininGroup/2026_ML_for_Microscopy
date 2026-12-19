"""Append traceable live Valency MCP provenance records for unhobbled-v3 registrations (idempotent)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mic3.provenance import ProvenanceRecord, export_markdown, log_provenance
from mic3.validator.unhobbled_replay import verify_unhobbled_trace


def append(directory: Path) -> int:
    log = Path("provenance/provenance.jsonl")
    previous = log.read_text() if log.exists() else ""
    added = 0
    for name in ("sonnet", "opus", "fable"):
        path = directory / f"{name}.json"
        if not path.exists():
            continue
        verify_unhobbled_trace(path, replay_code=False)
        data = json.loads(path.read_text())
        seal = data["sha256"]
        papers: dict[str, dict] = {}
        for i, t in enumerate(data["turns"], 1):
            req, res = t["request"], t["result"]
            for p in res.get("papers", []):
                if p["id"] not in papers or len(p.get("passage", "")) > len(papers[p["id"]].get("passage", "")):
                    papers[p["id"]] = p
            if req.get("action") != "register_hypothesis" or "hypothesis_id" not in res:
                continue
            tag = f"[Unhobbled {seal[:12]} {name} {res['hypothesis_id']}]"
            if tag in previous:
                continue
            cid = req["citation_id"]
            p = papers[cid]
            url = "https://doi.org/" + p["doi"] if p.get("doi") else ""
            log_provenance(
                ProvenanceRecord(
                    question=f"{tag} {req['title']}",
                    citation=f"{p['title']} [valency:{p['id']}]",
                    passage=(p.get("passage") or "(No abstract returned. Title only.)")[:500],
                    conditions=req["sampling_control"],
                    decision_changed=(
                        f"{path}, tool record {i}. Model rationale — {req['why']} "
                        f"Registered prediction — {req['prediction']} "
                        f"The numerical prediction is the model’s own derivation."
                    ),
                    source_url=url,
                )
            )
            previous += tag
            added += 1
    export_markdown()
    return added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path, default=Path("results/unhobbled"), nargs="?")
    n = append(ap.parse_args().directory)
    print(f"Appended {n} unhobbled-v3 Valency provenance records.")
