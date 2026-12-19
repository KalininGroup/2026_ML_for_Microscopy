"""Module 3 - Locate: find the challenge's target and centre it.

Every challenge says "the target may be outside the initial field". Read the TargetSpec
(microscopy.challenges.spec_for) to know what to look for.

Public API:
    solve(inst, briefing) -> Result          answer {"x": m, "y": m} = stage position that centres the target.
                                             Leaves the stage THERE so measure can image it.
    find_candidates(img, ro, spec, k) -> [Candidate]   detector on one frame (also an agent tool)
Pixel -> stage at srot=0, rot=0, tilt=0: dX = -(u-512)*pixel, dY = -(v-384)*pixel (docs/COMPETITION.md).
"""

import numpy as np

from microscopy import config, recorded, trace
from microscopy.align.focus import edge_score, focus_target
from microscopy.challenges import spec_for
from microscopy.instrument import Instrument
from microscopy.locate.detect import Candidate, find_candidates
from microscopy.locate.overview import StageMap, take_overview
from microscopy.locate.recognise import find_target
from microscopy.locate.salient import salient_spot
from microscopy.locate.search import raster_search
from microscopy.outage import keep_trying
from microscopy.types import Briefing, Result

__all__ = ["Candidate", "StageMap", "find_candidates", "find_target", "raster_search", "solve", "take_overview"]

STAGE_LIM = 6e-4  # the stage control stops here


def _salient_spot(stage_map: StageMap) -> Candidate:
    """Fallback when no shape matches: the middle of whatever stands out from the background, dust ignored.

    A guess, but it costs no extra writes. See salient.py for why it is not simply the spot with the most edges.
    """
    row, col, score = salient_spot(stage_map)
    x, y = stage_map.to_stage(row, col)
    return Candidate(float(col), float(row), x, y, score, "fallback: most salient spot, dust ignored")


def solve(inst: Instrument, briefing: Briefing, known: dict | None = None) -> Result:
    """Answer: {"x": metres, "y": metres}. Map the stage, recognise the target by shape, drive there, focus.

    Writes: one per map frame (the beam settings ride on the first), then one per focus image (the move onto the
    target rides on the first) and one to set the focus. Focusing happens here because the target is the first
    place with edges to focus on.
    `known` (default config.LOCATE_KNOWN[challenge]): {"x", "y", optional "focus"} from an earlier run; see _reuse.
    """
    spec = spec_for(briefing)
    beam = {} if spec.challenge_id in config.LOCATE_KEEP_BEAM else config.LOCATE_BEAM.get(spec.specimen, {})
    known = config.LOCATE_KNOWN.get(spec.challenge_id) if known is None else known
    known = known or _recorded_target(spec.challenge_id)
    if known:
        res = _reuse(inst, known, beam)
        if res is not None:
            trace.result("locate", res)
            return res
    stage_map = take_overview(inst, first=beam, tiles_y=config.OVERVIEW_TILES_Y.get(spec.challenge_id))
    found = find_target(stage_map, spec)
    best = found or _salient_spot(stage_map)
    x, y = (float(np.clip(p, -STAGE_LIM, STAGE_LIM)) for p in (best.stage_x, best.stage_y))
    ro = stage_map.readouts
    if "focus" not in ro:
        ro = keep_trying(inst.readouts, "reading the focus")
    wd = (ro.get("stage") or {}).get("wd")
    move = {"stageX": x, "stageY": y, "mag": 0.127 / config.FOCUS_FOV_M}
    mode = config.LOCATE_FOCUS.get(spec.challenge_id, config.LOCATE_FOCUS_DEFAULT)
    if mode == "none" and wd is not None:
        focus = float(wd) + config.FOCUS_WD_OFFSET_M
        keep_trying(lambda: inst.set(**move, focus=focus), "moving to the target")
        trace.emit("align", "autofocus", params={"focus": focus, "start": float(ro["focus"]), "images": 0},
                   why="large feature: focus set from the stage wd, no focus images")
        focus_score = None
    else:
        quick = {"points": 3, "fine": 0.0} if mode == "quick" else {}
        focus_score = focus_target(inst, float(ro["focus"]), None if wd is None else float(wd), first=move, **quick)
    if found:
        why = f"recognised {spec.feature} by shape (match {best.score:.2f}); position not refined, uncalibrated"
    else:
        why = f"nothing on the map looks like {spec.feature}: went to the most salient non-dust spot (a guess)"
    res = Result({"x": x, "y": y}, 0.0, why, debug={"candidate": best.to_dict(), "recognised": found is not None, "focus_score": focus_score})
    trace.result("locate", res)
    return res


def _recorded_target(challenge_id: str) -> dict | None:
    """Target position and focus from an earlier scored run (recorded.py), only where the server accepted the value
    measured there. _reuse checks only that the view has edges, not that it shows the right feature, so a position
    from a run that failed (the spiral run went to the heater) is not reused."""
    rec = recorded.settings(challenge_id)
    if not rec or not rec.get("target_verified") or not rec.get("target"):
        return None
    return {**rec["target"], **({"focus": rec["focus"]} if rec.get("focus") else {})}


def _reuse(inst: Instrument, known: dict, beam: dict) -> Result | None:
    """Go straight to known settings: one write (view as take_overview leaves it + beam + stage + focus) and one
    frame. Edges in that frame: done (2 requests). No edges: a quick focus search around the known focus (3 more
    images); still none: None, and the caller maps the stage as usual."""
    x, y = (float(np.clip(known[k], -STAGE_LIM, STAGE_LIM)) for k in ("x", "y"))
    view = {**beam, "srot": 0.0, "rot": 0.0, "tilt": 0.0, "bsX": 0.0, "bsY": 0.0, "res": "1024x768",
            "stageX": x, "stageY": y, "mag": 0.127 / config.FOCUS_FOV_M}
    if "focus" in known:
        view["focus"] = float(known["focus"])

    def look() -> tuple[np.ndarray, dict]:
        inst.set(**view)
        return inst.acquire()

    img, ro = keep_trying(look, "known target")
    score, sure = edge_score(img)
    trace.emit("locate", "known", params={"x": x, "y": y, "focus": ro.get("focus"), "score": score,
                                          "significance": sure})
    if sure < config.FOCUS_MIN_SIGNIFICANCE:
        wd = (ro.get("stage") or {}).get("wd")
        focus = float(view.get("focus", ro["focus"]))
        score = focus_target(inst, focus, None if "focus" in known or wd is None else float(wd), points=3, fine=0.0)
        if score <= 0:
            trace.emit("locate", "known", why="no edges at the known settings: mapping the stage instead")
            return None
    return Result({"x": x, "y": y}, 0.0, "known settings from an earlier run, edges seen in view",
                  debug={"known": dict(known), "focus_score": score, "recognised": True})
