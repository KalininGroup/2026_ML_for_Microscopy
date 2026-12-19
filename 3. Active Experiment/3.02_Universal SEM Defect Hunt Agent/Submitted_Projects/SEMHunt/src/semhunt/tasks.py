"""The nine tasks of challenge 3.2, from the public task table of the starter README.

Tolerances and answer kinds here are fall-backs: at run time the values of
``challenge(id)["answer_format"]`` win, and a mismatch is logged.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from math import cos, radians, sin, sqrt, tau


@dataclass(frozen=True)
class TaskSpec:
    key: str                 # short name: "particle-find"
    family: str              # detector family
    answer: str              # "locate" or "measure"
    tolerance: float         # meters for locate, relative for measure
    what: str
    unit: str

    @property
    def practice_id(self) -> str:
        return "try-hunt-" + self.key

    @property
    def scoring_id(self) -> str:
        return "hunt-" + self.key


TASKS: dict[str, TaskSpec] = {t.key: t for t in (
    TaskSpec("particle-find", "particle", "locate", 2e-6, "loose particle", "m"),
    TaskSpec("particle-size", "particle", "measure", 0.04, "particle diameter", "m"),
    TaskSpec("pad-crack", "pad_crack", "locate", 1.5e-6, "crack in a gold pad", "m"),
    TaskSpec("track-crack", "track_crack", "locate", 0.6e-6, "broken wire on metal layer 4", "m"),
    TaskSpec("track-short", "track_short", "locate", 0.6e-6, "short circuit on metal layer 3", "m"),
    TaskSpec("patch-etched", "patch", "locate", 3e-6, "missing film and pillars", "m"),
    TaskSpec("patch-unetched", "patch", "measure", 0.03, "side of the unetched square", "m"),
    TaskSpec("gap-particle", "gap_particle", "locate", 0.45e-6, "particle between electrodes", "m"),
    TaskSpec("cone-angle", "cone", "measure", 0.10, "pillar angle from vertical", "rad"),
)}


# Challenge 3.3, "Universal SEM Metrology" (server competition ``universal-sem-metrology``): sixteen measurements,
# scoring id ``um-<key>``, one submission per operator, no practice id. Tolerances from the server's task details
# (Dec 16); start state as for the hunt tasks (far from the center, tilted, rotated, column misaligned).
METROLOGY: dict[str, TaskSpec] = {t.key: t for t in (
    TaskSpec("lens-diameter", "metrology", "measure", 0.01, "outside diameter of the metalens", "m"),
    TaskSpec("lens-period", "metrology", "measure", 0.015, "row spacing of the square test lattice beside the metalens", "m"),
    TaskSpec("lens-pillar-diameter", "metrology", "measure", 0.03, "top diameter of a pillar in the test field beside the metalens", "m"),
    TaskSpec("mems-pitch", "metrology", "measure", 0.01, "distance between adjacent moving fingers of the MEMS comb", "m"),
    TaskSpec("mems-width", "metrology", "measure", 0.02, "width of an electrode finger of the MEMS comb", "m"),
    TaskSpec("mems-gap", "metrology", "measure", 0.03, "narrower gap beside a moving finger of the MEMS comb", "m"),
    TaskSpec("tilt-height", "metrology", "measure", 0.03, "height of a MEMS electrode finger, from a tilted view", "m"),
    TaskSpec("pic-grating-pitch", "metrology", "measure", 0.01, "pitch of the grating coupler of the photonic chip", "m"),
    TaskSpec("pic-grating-duty", "metrology", "measure", 0.03, "duty cycle of the grating coupler (tooth width over pitch)", "1"),
    TaskSpec("pic-spiral-pitch", "metrology", "measure", 0.02, "spacing of adjacent turns of the buried waveguide spiral", "m"),
    TaskSpec("pic-cladding", "metrology", "measure", 0.04, "oxide wall height over waveguide block height in the cladding window", "1"),
    TaskSpec("asic-pad", "metrology", "measure", 0.015, "full side of a square aluminum bond pad", "m"),
    TaskSpec("asic-m1-width", "metrology", "measure", 0.04, "width of an M1 track in the stepped passivation window", "m"),
    TaskSpec("asic-m2-width", "metrology", "measure", 0.04, "width of an M2 track in the stepped passivation window", "m"),
    TaskSpec("asic-m3-width", "metrology", "measure", 0.025, "width of an M3 track in the stepped passivation window", "m"),
    TaskSpec("asic-m4-width", "metrology", "measure", 0.02, "width of an M4 track in the stepped passivation window", "m"),
)}
UM_T_REF = 500.0             # the server's t_ref for these tasks (900 for the hunt tasks): 2 points a second
ALL: dict[str, TaskSpec] = {**TASKS, **METROLOGY}


def resolve(task_id: str) -> tuple[TaskSpec, bool]:
    """Task for an id in any of its spellings; the flag says whether the id is a practice id."""
    tid = task_id.strip()
    for prefix, practice in (("try-hunt-", True), ("hunt-", False)):
        if tid.startswith(prefix) and tid[len(prefix):] in TASKS:
            return TASKS[tid[len(prefix):]], practice
    if tid in TASKS:
        return TASKS[tid], True
    raise KeyError(f"unknown task '{task_id}'. Known: " + ", ".join(t.practice_id for t in TASKS.values()))


def practice_start(rng: random.Random) -> dict:
    """A random start for a practice run, with the distributions of the starter's ``randomizer.py``.

    The starter notebook draws these values on the client and sends them as the first ``set`` of a
    fresh practice run (one action); a scoring run gets its start from the server instead. Source:
    ``KalininGroup/2026_ML_for_Microscopy``, ``3.2_.../SEM Defect Hunt Starter/randomizer.py``
    (``random_settings``), re-implemented here.
    """
    def signed(a: float, b: float) -> float:
        return rng.choice([-1, 1]) * rng.uniform(a, b)

    r = 1e-6 * sqrt(rng.uniform(350 ** 2, 425 ** 2))
    theta = rng.uniform(0, tau)
    wd = rng.uniform(0.009, 0.012)
    return dict(stageX=r * cos(theta), stageY=r * sin(theta),
                rot=radians(rng.uniform(20, 340)), tilt=radians(rng.uniform(22, 34)),
                srot=radians(signed(25, 75)), wd=wd,
                focus=wd - 85e-6 + signed(350, 560) * 1e-6,
                bsX=signed(8, 16) * 1e-6, bsY=signed(8, 16) * 1e-6,
                stigX=rng.uniform(-0.045, 0.045), stigY=rng.uniform(-0.045, 0.045),
                mag=rng.randrange(750, 1451, 10), spot=rng.randint(5, 7),
                hv=rng.randrange(2500, 8500, 500), dwell=rng.choice([0.6e-6, 1e-6, 1.5e-6]),
                brightness=rng.randint(3, 12), contrast=rng.randint(46, 63),
                detector=rng.choice(["etd", "bse"]), res=rng.choice(["512x384", "1024x768"]))


def source_offset(controls: dict, rng: random.Random) -> dict:
    """Source tilt and shift offsets of the starter's ``sandbox_settings`` (a fresh sandbox is aligned)."""
    out = {}
    for prefix, low, high in (("gt", 0.33, 0.365), ("gs", 0.295, 0.35)):
        angle, radius = rng.uniform(0, tau), rng.uniform(low, high)
        out[prefix + "X"] = controls[prefix + "X"] + radius * cos(angle)
        out[prefix + "Y"] = controls[prefix + "Y"] + radius * sin(angle)
    return out
