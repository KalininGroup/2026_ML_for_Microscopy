"""Experiment memory: append-only candidate records + de-duplication + lineage. JSON on disk, atomic writes.

Unknown measurements are stored as ``null`` (never 0). ``evidence_kind`` is one of
live | replayed | historical | synthetic so a reader can always tell what was actually run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import dump_json

CANDIDATE_FIELDS = (
    "task", "algorithm_version", "candidate_id", "parent_id", "source_hash", "canonical_hash", "iteration", "model_id", "prompt",
    "input_tokens", "output_tokens", "estimated_cost_usd", "measured_cost_usd", "simulator_time_s", "camera_acquisitions",
    "success_rate", "clean_success_rate", "official_score", "failure_reason", "acceptance", "human_intervention",
    "status", "evidence_kind", "authorship", "diagnoses", "source", "notes", "created",
    # added in factory 1.1 (V5 integration): timing of every stage incl. rejected candidates, behaviour fingerprint,
    # benchmark profile, optional model proposal / ranked hypotheses
    "sandbox_time_s", "evaluation_wall_s", "behaviour_hash", "profile", "proposal", "llm_hypotheses")


def blank_candidate(**kw) -> dict:
    rec = {k: None for k in CANDIDATE_FIELDS}
    rec.update(kw)
    rec.setdefault("created", time.time())
    return rec


class ExperimentMemory:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.candidates: list[dict] = []
        if self.path.exists():
            self.candidates = json.loads(self.path.read_text()).get("candidates", [])

    def save(self):
        dump_json({"schema": "parallax-factory-memory/1", "candidates": self.candidates}, self.path)

    # -- queries -------------------------------------------------------------------------------
    def for_task(self, task: str) -> list[dict]:
        return [c for c in self.candidates if c["task"] == task]

    def find_equivalent(self, task: str, canonical_hash: str) -> dict | None:
        for c in self.for_task(task):
            if c.get("canonical_hash") == canonical_hash:
                return c
        return None

    def find_behaviour_twin(self, task: str, behaviour_hash: str | None) -> dict | None:
        """A candidate whose kernel gave identical outputs on every oracle probe (behaviourally equivalent)."""
        if not behaviour_hash:
            return None
        for c in self.for_task(task):
            if c.get("behaviour_hash") == behaviour_hash:
                return c
        return None

    def ancestry(self, candidate_id: str) -> list[str]:
        """candidate_id, its parent, grandparent, ... (version history of one line of descent)."""
        byid = {c["candidate_id"]: c for c in self.candidates}
        out, cur = [], candidate_id
        while cur and cur in byid and cur not in out:
            out.append(cur)
            cur = byid[cur].get("parent_id")
        return out

    def best(self, task: str) -> dict | None:
        ok = [c for c in self.for_task(task) if c.get("acceptance") == "promoted"]
        return ok[-1] if ok else None

    def next_id(self, task: str) -> str:
        return f"{task}-c{len(self.for_task(task)) + 1:03d}"

    def add(self, rec: dict) -> dict:
        self.candidates.append(rec)
        self.save()
        return rec

    def lineage(self) -> dict:
        nodes = {c["candidate_id"]: dict(task=c["task"], parent=c["parent_id"], iteration=c["iteration"], status=c["status"],
                                        acceptance=c["acceptance"], source_hash=(c.get("source_hash") or "")[:12],
                                        official_score=c["official_score"], failure_reason=c["failure_reason"]) for c in self.candidates}
        children: dict = {}
        for cid, n in nodes.items():
            children.setdefault(n["parent"], []).append(cid)
        return dict(nodes=nodes, roots=children.get(None, []), children=children)
