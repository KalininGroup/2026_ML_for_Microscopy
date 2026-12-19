"""Development-time knowledge base for prompts (never imported by an exported skill).

Sources (all team development evidence, numbers only):
  * experiments/control_v5/factory_support/  V5 vision study: observations, failure patterns, repair rules, parameter space
  * factory/vendor/failure_classifier_v4.py  Control V4 rule classifier (categories, causes, repairs)
  * experiments/compat_20261217/calibration/ measured C2 walk target per benchmark profile
Per-seed reference labels (factory_support/benchmark_examples.json) are deliberately NOT put into prompts.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import PROFILES, ROOT, active_profile

SUPPORT = ROOT / "experiments" / "control_v5" / "factory_support"
EXCLUDED_FROM_PROMPTS = ("benchmark_examples.json",)   # contains per-seed reference counts


def _j(name):
    p = SUPPORT / name
    return json.loads(p.read_text()) if p.exists() else None


def v4_rules() -> list[dict]:
    from .vendor.failure_classifier_v4 import RULES
    return [dict(key=k, category=v[0], causes=v[1], repair=v[2], experiment=v[3], auto=v[4]) for k, v in RULES.items()]


def c2_calibration(profile: str | None = None) -> dict:
    prof = PROFILES[active_profile(profile)]
    p = ROOT / prof["calibration"]
    d = json.loads(p.read_text()) if p.exists() else {}
    return dict(profile=active_profile(profile), walk_target_nm=list(prof["c2_walk_target_nm"]),
                measured_target_nm=d.get("walk_target_median"), measured_gain=d.get("gain_median"), evidence=prof["calibration"])


def observations(task: str, profile: str | None = None, limit: int = 1800) -> str:
    """Compact, numbers-only observations for the propose/repair prompts of ``task``.
    FACTORY_KNOWLEDGE=0 disables them (blind repair experiments: the model then sees only the diagnosis)."""
    import os
    if os.environ.get("FACTORY_KNOWLEDGE", "1") == "0":
        return "[] (knowledge base disabled for this run)"
    out: dict = {}
    if task == "find_particles":
        obs = _j("observations.json") or {}
        out["v5_measured"] = [{k: m.get(k) for k in ("split", "method", "n", "passed", "mean", "minimum", "precision", "recall")}
                              for m in obs.get("measured", [])][:6]
        out["failure_patterns"] = [{k: p.get(k) for k in ("id", "symptom", "likely_cause", "repair", "causal_status")} for p in (_j("vision_failure_patterns.json") or [])]
        out["repair_rules"] = [{k: r.get(k) for k in ("pattern", "proposed_action", "gate")} for r in (_j("repair_rules.json") or [])]
    if task == "center_c2_aperture":
        out["c2_calibration"] = c2_calibration(profile)
        out["physics"] = ("walk(x) = G (x - x_centre) + b0; G ~ +/-350 nm per um per axis (image y reversed); "
                          "b0 = walk of a centred aperture on this twin revision (measured, factory side)")
    out["v4_failure_categories"] = [dict(category=r["category"], repair=r["repair"]) for r in v4_rules()][:12]
    s = json.dumps(out, default=str)
    return s if len(s) <= limit else s[:limit] + "...(truncated)"
