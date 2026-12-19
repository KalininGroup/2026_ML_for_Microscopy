"""Prompt management: templates live in prompts/*.txt; variables are written {{name}}."""
from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT
from .specs import SPECS

PROMPT_DIR = ROOT / "prompts"


def load(name: str) -> str:
    return (PROMPT_DIR / name).read_text()


def render(name: str, **vars) -> str:
    text = load(name)
    for k, v in vars.items():
        text = text.replace("{{" + k + "}}", v if isinstance(v, str) else json.dumps(v, default=str))
    return text


def history_text(attempts: list[dict], limit: int = 6) -> str:
    """Compact, numbers-only digest of earlier attempts (hash prefix, outcome, key metrics). No ground-truth images or seeds."""
    rows = []
    for a in attempts[-limit:]:
        rows.append(dict(hash=(a.get("canonical_hash") or "")[:10], outcome=a.get("status"), failure=a.get("failure_reason"),
                         clean_rate=a.get("clean_success_rate"), score=a.get("official_score")))
    return json.dumps(rows) if rows else "[]"


def generation_prompt(task: str, attempts: list[dict], profile: str | None = None) -> str:
    """Initial generation: the verbatim historical prompt (+ a digest of earlier attempts when memory has any).
    For the C2 task the human calibration values in the historical prompt belong to the pinned benchmark; on another
    profile the measured target of that profile is substituted (see docs/COMPATIBILITY.md)."""
    from .config import PROFILES, active_profile
    spec = SPECS[task]
    base = load(spec.prompt_file)
    if task == "center_c2_aperture":
        tx, ty = PROFILES[active_profile(profile)]["c2_walk_target_nm"]
        base = base.replace("Target slopes (1600,-1200)", f"Target slopes ({tx:g},{ty:g})")
    if spec.mode == "kernel":
        base = load("_kernel_rules.txt") + base
    if attempts:
        base += "\nEarlier attempts for this task (do not repeat an equivalent function): " + history_text(attempts)
    return base


def repair_prompt(task: str, source: str, diagnoses: list[dict], attempts: list[dict], profile: str | None = None) -> str:
    from .knowledge import observations
    spec = SPECS[task]
    return render("repair.txt", task_title=spec.title, kernel_doc=spec.kernel_doc, source=source,
                  diagnosis_json=json.dumps(diagnoses[:6], indent=1, default=str)[:5000], history=history_text(attempts),
                  observations=observations(task, profile))
