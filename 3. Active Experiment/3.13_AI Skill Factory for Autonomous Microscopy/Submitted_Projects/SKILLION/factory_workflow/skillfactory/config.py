"""Paths, model, budgets, seed splits. Nothing secret: the API key comes from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                 # <repo>/factory_workflow
REPO = ROOT.parent                                         # team repo root


def _find_mlm3() -> Path:
    """$MLM3, else MLM3_Challenges cloned next to the repo, else in <repo>/code/ (ignored by git)."""
    if os.environ.get("MLM3"):
        return Path(os.environ["MLM3"])
    for c in (REPO.parent / "MLM3_Challenges", REPO / "code" / "MLM3_Challenges"):
        if c.is_dir():
            return c
    return REPO.parent / "MLM3_Challenges"


MLM3 = _find_mlm3()
RUNS = Path(os.environ.get("SF_RUNS", ROOT / "runs"))      # iterations, frames, events (not versioned)
# REFERENCE (decision 17 Dec): out/ holds the team's VALIDATED skills (>= 9/10 on the chained bench 1000-1009). They are
# the ground truth the factory must reach: the factory reads them (kitgen, comparison) and never writes them.
REFERENCE_OUT = ROOT / "out"
# their bench on the holdout seeds (1000-1009, chain start), what a factory freeze is compared with
REFERENCE_BENCH = {
    "center_c2_aperture": ROOT / "candidates" / "center_c2_aperture_validated" / "bench_1000-1009.json",
    "eucentric_height": ROOT / "candidates" / "eucentric_height_validated" / "bench_1000-1009.json",
    "tem_autofocus": ROOT / "candidates" / "tem_autofocus_v9b" / "bench_1000-1009.json",
    "raster_count": ROOT / "candidates" / "raster_count_v2" / "bench_1000-1009.json",
    "find_particles": ROOT / "candidates" / "find_particles_v3" / "bench_1000-1009.json",
}
# where the factory writes what it freezes: a separate folder, compared with the reference, never copied over it
SKILLS_OUT = Path(os.environ.get("SF_FACTORY_OUT", ROOT / "factory_out"))
LESSONS = ROOT / "docs" / "lessons.md"                     # shared memory, versioned

MODEL = os.environ.get("FACTORY_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("FACTORY_EFFORT", "high")

TASKS = ["center_c2_aperture", "eucentric_height", "tem_autofocus", "find_particles", "raster_count"]   # dependency order (tasks.ORDER)


@dataclass
class Seeds:
    """train = what the LLM sees; val = gate before freezing; holdout = reported only, never optimised on."""
    smoke: tuple = (1, 2)
    train: tuple = (1, 2, 3, 4, 5)
    val: tuple = (101, 102, 103, 104, 105)
    holdout: tuple = tuple(range(1000, 1010))
    # --select-seeds: train / val picked from these pools by the seed survey so that every start condition
    # (beam off the field, large error...) is represented; smoke = one normal + one hard seed.
    select: bool = False                                 # `run` turns it on (--no-select-seeds to keep the lists above)
    train_pool: tuple = tuple(range(1, 31))
    val_pool: tuple = tuple(range(101, 131))
    n_train: int = 6
    n_val: int = 6
    labels: dict = field(default_factory=dict)           # seed -> start condition (filled by the selection)


@dataclass
class Budget:
    max_iterations: int = 8                                # LLM calls per task
    target_success: float = 1.0                            # on train before trying val
    val_success: float = 0.8                               # to freeze
    max_worst_error: float = 0.7                           # freeze only if the worst train seed used <= 70 % of the
                                                           # tolerance (a 100 % train at the limit fails on new seeds)
    harden_iterations: int = 2                             # extra LLM calls allowed to widen that margin
    per_seed_timeout_s: float = 240.0
    seed_cap_s: float = 150.0                              # skill time per seed before the factory stops it (fail)
    images_in_feedback: int = 2


@dataclass
class Config:
    model: str = MODEL
    effort: str = EFFORT
    port: int = 7524
    fake: bool = False                                     # fake LLM + fake twin (demo, dashboard, tests)
    # find_particles / raster_count: on the official bench they start on the column the previous task left
    # (randomized by eucentric_height / center_c2_aperture, never reset). The factory reproduces it: twin.randomize=<seed>
    # before prepare, on every seed except the official `bench` command (decision 0012).
    chain_start: bool = True
    seeds: Seeds = field(default_factory=Seeds)
    budget: Budget = field(default_factory=Budget)
