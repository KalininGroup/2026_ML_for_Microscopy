"""Module 2 - Align: get from the challenge start state to a sharp, aligned image.

Every challenge starts with severe column misalignment, defocus, tilt and scan rotation, and
autoFocus/autoStig/autoSource/autoLens/autoStigCentre are LOCKED. In the sandbox they are
unlocked: use them as ground truth (see TASK.md).

Public API (locate, measure and the agent call these: keep the signatures):
    ensure_imaging(inst) -> dict|None   vacuum + beam on; returns the settled state if nothing had to be done
    autofocus(inst) -> float            focus on what is in view, returns the edge score (0 = nothing there)
    autostig(inst) -> float             remove diagonal astigmatism (upright edges in view), returns stigY
    align_column(inst) -> dict          source/aperture/stig-centre; returns panel meters (optional start=, state=,
                                        parts=)
    solve(inst, briefing) -> Result     whole align stage; answer is always {}
"""

from microscopy import recorded, trace
from microscopy.align.column import align_column
from microscopy.align.focus import autofocus, autostig
from microscopy.align.startup import ensure_imaging
from microscopy.instrument import Instrument
from microscopy.types import Briefing, Result

__all__ = ["align_column", "autofocus", "autostig", "ensure_imaging", "solve"]


def solve(inst: Instrument, briefing: Briefing) -> Result:
    """Align the column by its meters. Answer is {} (never submitted).

    No autofocus here: the start view is usually empty, so there is nothing to focus on. The stage map tolerates
    the blur, and locate focuses once it is on the target.

    With config.USE_RECORDED_SETTINGS, the knob values an earlier run of this challenge ended on are tried first
    (1 write); align_column reads the meters there and aligns as usual from that point if they are not good.
    """
    known = recorded.settings(briefing.id)
    meters = align_column(inst, start=known["column"] if known else None, state=ensure_imaging(inst))
    res = Result(answer={}, confidence=0.0, why=f"column: gun {meters['gun_pct']} %, wobble {meters['wobble_px']} px; "
                     "focus is left to locate; stigmation not done; uncalibrated",
                 debug={"panel": meters})
    trace.result("align", res)
    return res
