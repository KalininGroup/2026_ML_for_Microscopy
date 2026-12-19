"""Build dashboard evidence JSON from official result files and embed it into the dashboard HTML (no manual rewriting)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import ROOT, dump_json

START = '<script type="application/json" id="evidence">'
END = "</script>"


def load_official(p: Path) -> dict:
    """Accept an official result ({score,tasks}), a Control-V4 raw session ({official:{...}}) or a factory evaluate output."""
    d = json.loads(Path(p).read_text())
    d = d.get("official", d)
    if "tasks" not in d or "score" not in d:
        raise ValueError(f"{p}: not an official-format result")
    return dict(score=d["score"], tasks={t: dict(score=b["score"], success_rate=b["success_rate"], mean_seconds=b["mean_seconds"], runs=b["runs"]) for t, b in d["tasks"].items()})


def build_evidence(v4_dir: Path | None = None, extra: dict[str, list[Path]] | None = None, pilot: Path | None = None) -> dict:
    raw = Path(v4_dir or ROOT / "experiments" / "control_v4" / "raw")
    ev = {"v4_groups": {str(g): load_official(raw / f"group_{g}.json") for g in (1, 4, 7, 10)}}
    for key, files in (extra or {}).items():      # e.g. {"v5_groups": [group1.json, ...]}
        if not re.fullmatch(r"v\d+_groups", key):
            raise ValueError("dataset key must look like v5_groups")
        ev[key] = {str(i + 1): load_official(f) for i, f in enumerate(files)}
    p = Path(pilot or ROOT / "experiments" / "pilot" / "dashboard_evidence.json")
    ev["height_repair_pilot"] = json.loads(p.read_text())["height_repair_pilot"]
    return ev


def embed(html_path: Path, evidence: dict, out_path: Path) -> None:
    html = Path(html_path).read_text()
    i = html.index(START) + len(START)
    j = html.index(END, i)
    payload = json.dumps(evidence, separators=(",", ":")).replace("</", "<\\/")
    Path(out_path).write_text(html[:i] + payload + html[j:])
