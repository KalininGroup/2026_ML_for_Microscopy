"""Ground truth for a case, from wherever it exists.

    fake      exact: the synthetic scene (column truth, target position, value)
    fixtures  column truth recorded from the sandbox autos; target/value only if labels.json exists
    live      column truth by running the sandbox autos AFTER the solver (sandbox only); no target/value
"""

from __future__ import annotations

import math

from microscopy.instrument import Instrument
from microscopy.instrument.fake import FakeSession

COLUMN = ("focus", "stigX", "stigY", "gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")
AUTOS = ("autoSource", "autoLens", "autoStigCentre", "autoFocus", "autoStig")
NAN = float("nan")


def is_fake(inst: Instrument) -> bool:
    return isinstance(inst.s, FakeSession)


def column_errors(inst: Instrument) -> dict[str, float]:
    """Control minus truth for each column control. Live: runs the sandbox autos (changes the state!)."""
    if is_fake(inst):
        return inst.s.errors()
    before = inst.controls()
    for a in AUTOS:
        inst.act(a)
    after = inst.controls()
    return {k: float(before[k]) - float(after[k]) for k in COLUMN if k in before}


def make_aligned(inst: Instrument) -> None:
    """Oracle: put the column at the truth (isolates locate/measure from align)."""
    if is_fake(inst):
        tr = inst.s.scene.truth
        inst.s.set(focus=inst.s.focus_true(), **{k: tr[k] for k in COLUMN[1:] if k in tr})
        return
    for a in AUTOS:
        inst.act(a)


def target(inst: Instrument, challenge_id: str) -> dict:
    """{"x", "y", "value"} where known, NaN otherwise."""
    t = inst.s.scene.targets.get(challenge_id, {}) if is_fake(inst) else {}
    return {"x": float(t.get("x", NAN)), "y": float(t.get("y", NAN)), "value": float(t.get("value", NAN))}


def go_to_target(inst: Instrument, challenge_id: str) -> bool:
    """Oracle: centre the true target (isolates measure from locate). False if the target is unknown."""
    t = target(inst, challenge_id)
    if math.isnan(t["x"]):
        return False
    # The start state's beam shift (up to 18 um) would push small targets out of view; locate clears it too.
    inst.set(srot=0.0, rot=0.0, tilt=0.0, bsX=0.0, bsY=0.0)
    inst.move_to(t["x"], t["y"])
    return True
