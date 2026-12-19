"""Guessed task set-ups for the public simulator page.

The real definitions (specimen, seed, options, hidden misalignments, defect size, start state)
are on the organizers' server and are not known. These set-ups pair each task of the public task
table with the flaw of the same name that the page's specimen builders offer, pick a seed, and
start from the distributions of the starter's ``randomizer.py``. They are for exercising the
pipeline, not for predicting a score.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from ..tasks import TASKS, TaskSpec, practice_start, source_offset

LOCKED = ["autoBrightness", "autoCB", "autoContrast", "autoFocus", "autoLens", "autoSource", "autoStig",
          "autoStigCentre", "misalign", "specimen", "seed", "load", "unload", "clearHistory"]


@dataclass(frozen=True)
class PageTask:
    specimens: tuple[str, ...]
    flaw: str
    anchor: str | None          # GEN.points key of the target (locate)
    truth_key: str | None       # GEN.params key of the truth (measure)
    size_um: float              # guessed "size" of the target for the >= 15 px rule (pessimistic)


PAGE_TASKS: dict[str, PageTask] = {
    "particle-find": PageTask(("soimems", "asic", "metalens"), "particle", "particle", None, 5.0),
    "particle-size": PageTask(("soimems", "asic", "metalens"), "particle", None, "particle_d", 5.0),
    "pad-crack": PageTask(("soimems",), "pad_crack", "pad_crack", None, 1.0),
    "track-crack": PageTask(("asic",), "track_crack", "track_crack", None, 0.5),
    "track-short": PageTask(("asic",), "track_short", "track_short", None, 1.2),
    "patch-etched": PageTask(("metalens",), "patch_etched", "patch_etched", None, 30.0),
    "patch-unetched": PageTask(("metalens",), "patch_unetched", None, "patch_size", 30.0),
    "gap-particle": PageTask(("soimems",), "gap_particle", "gap_particle", None, 0.3),
    "cone-angle": PageTask(("metalens",), "cone", None, "cone_angle", 1.0),
    # measurements with no flaw (tasks.METROLOGY): the truth is a parameter the specimen builder draws
    "lens-diameter": PageTask(("metalens",), "", None, "lens_d", 1.0),
    "mems-pitch": PageTask(("soimems",), "", None, "electrode_pitch", 1.0),
    "mems-width": PageTask(("soimems",), "", None, "electrode_w", 1.0),
    "pic-grating-pitch": PageTask(("photonic",), "", None, "gc_pitch", 1.0),
    "pic-spiral-pitch": PageTask(("photonic",), "", None, "spiral_pitch", 1.0),
    "mems-gap": PageTask(("soimems",), "", None, "electrode_gap", 1.0),
    "tilt-height": PageTask(("soimems",), "", None, "device_t", 1.0),
    "lens-period": PageTask(("metalens",), "", None, "lattice_period", 1.0),
    "lens-pillar-diameter": PageTask(("metalens",), "", None, "pillar_diameter", 1.0),
    "pic-grating-duty": PageTask(("photonic",), "", None, "gc_duty", 1.0),
    "pic-cladding": PageTask(("photonic",), "", None, "clad_wg_ratio", 1.0),
    "asic-pad": PageTask(("asic",), "", None, "pad_size", 1.0),
    "asic-m1-width": PageTask(("asic",), "", None, "m1_w", 1.0),
    "asic-m2-width": PageTask(("asic",), "", None, "m2_w", 1.0),
    "asic-m3-width": PageTask(("asic",), "", None, "m3_w", 1.0),
    "asic-m4-width": PageTask(("asic",), "", None, "m4_w", 1.0),
}


def make(sim, key: str, seed: int, harsh: bool = False, specimen: str | None = None,
         practice_limits: bool = True) -> dict:
    """Configure ``sim`` (a ``PageSim``) for a guessed version of task ``key`` and return its description.

    Args:
        harsh: keep the page's seeded astigmatism, aperture and stigmator-center errors (the page's
            default for a seed). Otherwise they are zero, which is what the starter's small stigmator
            offsets suggest but does not prove.
    """
    spec: TaskSpec = TASKS[key]
    pt = PAGE_TASKS[key]
    rng = random.Random(seed * 7919 + 13)
    name = specimen or pt.specimens[seed % len(pt.specimens)]
    cfg: dict = {"specimen": name, "seed32": int(seed), "dust": 0, "flaws": [pt.flaw], "lock": LOCKED,
                 "defects": ([{"id": "target", "anchor": pt.anchor, "at": [0, 0, 0], "size": pt.size_um,
                               "skip": [], "prims": []}] if pt.anchor else [])}
    if not harsh:
        cfg["hidden"] = {"A0": [0, 0], "P0": [0, 0], "SC0": [0, 0]}
    sim.configure(cfg)                       # the gun is aligned after this
    start = practice_start(rng)
    start.update(source_offset(sim.get(), rng))
    r = sim.js("(v) => semApi.set(v)", start)          # not an operator action: part of the set-up
    sim.wait(0.5)
    sim.t_start = float(sim.js("() => performance.now() / 1000"))
    sim.actions = sim.attempts = 0
    chal = {"id": "page-" + spec.practice_id, "title": f"local page · {spec.what}", "specimen": name,
            "brief": f"(local guess) {spec.what}", "answer": spec.answer,
            "budget": {"time": 1200.0 if practice_limits else 600.0, "dose": None,
                       "actions": 420 if practice_limits else 150, "attempts": 3 if practice_limits else 1},
            "answer_format": {"type": spec.answer, "tolerance": spec.tolerance,
                              "tolerance_unit": "m" if spec.answer == "locate" else "relative"},
            "timing": "simulated", "scoring": {"t_ref": 300.0, "custom": False},
            "locked": LOCKED, "start": {"controls": start, "set_reply_ok": bool(r.get("ok"))},
            "tolerance": spec.tolerance, "defect_id": "target", "truth_key": pt.truth_key, "seed": seed, "harsh": harsh}
    sim.chal = chal
    return chal
