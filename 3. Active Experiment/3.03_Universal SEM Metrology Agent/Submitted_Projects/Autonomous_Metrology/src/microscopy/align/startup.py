"""Vacuum + beam: get from any start state to an image. Baseline (works on sandbox and fake)."""

from __future__ import annotations

from microscopy import trace
from microscopy.align.column import settled_state
from microscopy.instrument import Instrument
from microscopy.outage import keep_trying

PUMP_TIMEOUT_S = 120.0  # instrument (simulated) seconds


def ensure_imaging(inst: Instrument) -> dict | None:
    """Pump if vented, switch the beam on. Safe to call repeatedly (reads state first).

    Returns the settled state ({"readouts", "controls"}, panel meters fresh) when nothing had to be done, which is
    how the challenges start: one request in all, and align_column(inst, state=...) can start from it.
    Returns None after pumping or switching the beam on.
    """
    state = keep_trying(lambda: settled_state(inst), "vacuum and beam check")
    ro = state["readouts"]
    acted = False
    if ro.get("vacuum") != "vac":
        if ro.get("vacuum") == "vented":
            inst.act("pump")
            trace.emit("align", "pump", why="chamber vented: pumping")
        waited = 0.0
        while inst.readouts().get("vacuum") != "vac" and waited < PUMP_TIMEOUT_S:
            inst.wait(10.0)  # wait is free (not a write)
            waited += 10.0
        ro, acted = keep_trying(inst.readouts, "vacuum and beam check"), True
    if not ro.get("beam"):
        inst.act("beamOn")
        trace.emit("align", "beam_on", why="beam was off")
        acted = True
    return None if acted else state
