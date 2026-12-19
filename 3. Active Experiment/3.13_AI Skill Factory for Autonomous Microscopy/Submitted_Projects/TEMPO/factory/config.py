"""Central configuration: paths, seed partitions, pricing, budgets, safety constants.

Everything that a judge might want to audit lives here so it is easy to find.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------------
# Seed partitions (team convention; the challenge reserves unseen seeds for the jury)
# ----------------------------------------------------------------------------
DEV_SEEDS = range(1, 61)            # factory may learn from these (ground truth permitted by the challenge)
VALIDATION_SEEDS = range(201, 221)  # frozen-candidate validation only; never shown to a model
FINAL_SEEDS = range(1001, 1021)     # NEVER used in development. Any request touching them is refused.

# Defaults for a development run (small on purpose: simulator time is the scarce resource)
DEFAULT_DEV_SEEDS = (1, 2, 3)
DEFAULT_REGRESSION_SEEDS = (41, 42, 43)

SCORE_TIME_CONSTANT_S = 300.0       # official: success_rate / (1 + mean_seconds / 300)

# Pinned upstream versions used for every recorded experiment (see experiments/control_v4/configurations/provenance.json)
PINNED = {
    "MLM3_Challenges": "d6834ac13f300287f8173b1e04aa4e862eebc360",
    "EDMORE": "82263a15a1d7be477c970e7fa24680b154ec2aea",
}

# ----------------------------------------------------------------------------
# Benchmark compatibility profiles (see docs/COMPATIBILITY.md, compat/profiles.json).
# The jury deployment is NOT known; both profiles are kept side by side and never silently swapped.
#   c2_walk_target_nm: intensity walk (nm per unit intensity, image frame) that a CENTRED C2 aperture shows on that
#   twin, MEASURED by compat/c2_walk_calibration.py with twin truth (factory side only). It parameterises the
#   development oracle for the C2 kernel and the C2 skill's target constant.
# ----------------------------------------------------------------------------
PROFILES = {
    "pinned-d6834ac": dict(
        MLM3_Challenges="d6834ac13f300287f8173b1e04aa4e862eebc360", EDMORE="82263a15a1d7be477c970e7fa24680b154ec2aea",
        upstream_dir="upstream", c2_walk_target_nm=(1600.0, -1200.0), skills_dir="releases/V5/skills",
        note="historical benchmark of every recorded experiment (V4, V5). Twin starts with a fixed intensity shift of 2000 nm/unit.",
        calibration="experiments/compat_20261217/calibration/pinned.json"),
    "public-2286959": dict(
        MLM3_Challenges="22869598d4662abd09d95ef509d1f6e68bbcf054", EDMORE="aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae",
        upstream_dir="upstream/public", c2_walk_target_nm=(0.0, 0.0), skills_dir="skills",
        note="public main inspected 2026-12-17: reset start state, C2 task with the beam on the C2 lens axis (cax 0), calStage reset.",
        calibration="experiments/compat_20261217/calibration/public_main.json"),
}
DEFAULT_PROFILE = "public-2286959"
HISTORICAL_PROFILE = "pinned-d6834ac"


def active_profile(name: str | None = None) -> str:
    name = name or os.environ.get("FACTORY_PROFILE") or DEFAULT_PROFILE
    if name in ("pinned", "historical"):
        name = HISTORICAL_PROFILE
    if name in ("public", "current"):
        name = DEFAULT_PROFILE
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)} (aliases: pinned, public)")
    return name


def oracle_params(profile: str | None = None) -> dict:
    """Development-oracle constants of a profile (passed into the sandbox; never shipped in a skill)."""
    return {"c2_walk_target_nm": list(PROFILES[active_profile(profile)]["c2_walk_target_nm"])}


# ----------------------------------------------------------------------------
# Model + price (the price is an *assumption* used only to ESTIMATE cost; tokens are measured)
# ----------------------------------------------------------------------------
DEFAULT_MODEL = "claude-sonnet-5"   # model id recorded in every historical usage.json
PRICE_USD_PER_MTOK_INPUT = 2.0      # matches the historical ledger (claude_model.py: cost = in*2 + out*10 microdollars)
PRICE_USD_PER_MTOK_OUTPUT = 10.0
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class SeedPolicyError(ValueError):
    """Raised when a request would use a seed that policy forbids for the requested partition."""


def check_seeds(seeds, partition: str = "dev") -> list[int]:
    """Enforce the seed policy. Final-evaluation seeds are refused unconditionally."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SeedPolicyError("no seeds given")
    allowed = {"dev": DEV_SEEDS, "validation": VALIDATION_SEEDS}.get(partition)
    if allowed is None:
        raise SeedPolicyError(f"unknown partition {partition!r}")
    for s in seeds:
        if s in FINAL_SEEDS:
            raise SeedPolicyError(f"seed {s} is a FINAL evaluation seed (1001-1020); never used in development")
        if s not in allowed:
            raise SeedPolicyError(f"seed {s} is outside the {partition} partition {allowed.start}-{allowed.stop - 1}")
    return seeds


@dataclass
class Budget:
    """Configurable stopping conditions. All are enforced deterministically in Python."""
    max_iterations: int = 4          # per task
    max_cost_usd: float = 2.0        # estimated cost cap for this run (all tasks)
    max_wall_s: float = 3600.0
    patience: int = 2                # stop after this many consecutive non-improving evaluated candidates
    max_repeats: int = 2             # stop after this many consecutive duplicate/equivalent candidates
    min_improvement: float = 0.001   # score gain that counts as "meaningful"
    target_score: float | None = None  # stop (converged) when a promoted candidate reaches this score
    min_clean_rate: float = 1.0      # a candidate is eligible for promotion only at this clean-pass rate

    def to_dict(self):
        return asdict(self)


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env into os.environ (never overriding real env vars). Never prints values."""
    p = path or (ROOT / ".env")
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip("'\"")
        if v and k not in os.environ:
            os.environ[k] = v


def dump_json(obj, path: Path) -> None:
    """Atomic JSON write (used for checkpoints so an interrupted run never leaves a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str, sort_keys=False))
    os.replace(tmp, path)
