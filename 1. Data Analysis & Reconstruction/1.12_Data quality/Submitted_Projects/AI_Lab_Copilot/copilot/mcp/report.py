"""The report at the end of a session: the facts come from the logs, the words from the agent.

    facts(views, folder)             # dict: what the agent is given; views: one ScanView per scan
    check_numbers(text, facts)       # (how many numbers the text holds, those that are not in the facts)
    save(folder, text, facts)        # report.md in the session folder

Nothing here reads a truth file. Scans are called "scan 1", "scan 2", ... as in the viewer.

Which lines to trust (`line_ranges`): the tip alarm comes late, up to 23 lines in the 48 scans of
`results/track_b/demo_seeds_500_547_model_v3.txt`, and the second-tip check dates the change to the first doubled object. So the
UNCERTAIN lines before the earlier of the two are called uncertain, and everything from there on is after the change.

    conda run -n microhack python -m copilot.mcp.report          (self-check, repo root)
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from copilot.mcp.tuning import read_runs
from copilot.viewer.scan_view import LINE_CHECK, SECOND_TIP, ScanView

__all__ = ["facts", "line_ranges", "check_numbers", "save", "read", "REPORT_FILE", "MAX_CHARS"]

REPORT_FILE = "report.md"
MAX_CHARS = 1500
AS_DELIVERED = "not measured: no tip change was found, so the tip counts as delivered"
UNCERTAIN = 24                          # lines before the first sign of a change
_DECISIONS = ("exchange_tip", "continue", "stop")


def _num(x, digits: int = 2):
    return None if x is None or not math.isfinite(x) else round(float(x), digits)


def line_ranges(view: ScanView) -> dict:
    """{"before_tip_change", "uncertain", "after_tip_change"}: [first, last] or None."""
    n = view.lines_done
    if not view.events:
        return {"before_tip_change": [0, n - 1] if n else None, "uncertain": None, "after_tip_change": None}
    first = min(e.line if e.onset_line is None else min(e.onset_line, e.line) for e in view.events)
    sure = max(first - UNCERTAIN, 0)
    return {"before_tip_change": [0, sure - 1] if sure else None, "uncertain": [sure, first - 1] if first > sure else None,
            "after_tip_change": [first, n - 1]}


def _quality(records, as_delivered: bool = False) -> dict | None:
    """as_delivered: no tip change was found, so the tip is taken to be the delivered one and its error is 0 by definition: not a number to report."""
    q = next((q for q in reversed(records) if q.parts.get("state") == "scored"), None)
    if q is None:
        return None
    p = q.parts
    return {"at_line": q.line, "quality": _num(p.get("combined")), "limited_by": {"tip": "the tip", "within": "lag and noise"}.get(p.get("limited_by")),
            "tip_error_nm": AS_DELIVERED if as_delivered else _num(p.get("tip_error_nm")), "feedback_lag_nm": _num(p.get("tracking_nm")), "noise_nm": _num(p.get("line_noise_nm"))}


def _sources(view: ScanView) -> list[dict]:
    """Where the tip shape on the operator's screen came from, and from which line on."""
    out = [{"from_line": 0, "source": "as delivered"}]
    second = next((e for e in view.events if e.source == SECOND_TIP), None)
    for m in view.tip_maps:
        what = "reconstruction from the recorded objects" if m.source == "blind reconstruction" else "neural network"
        if what != out[-1]["source"] and (second is None or m.line < second.line):
            out.append({"from_line": m.line, "source": what})
    return out + ([] if second is None else [{"from_line": second.line, "source": "doubled objects (two tips)"}])


def _scan(view: ScanView, number: int) -> dict:
    ranges = line_ranges(view)
    changed = ranges["after_tip_change"]
    rate, gains = view.header.line_rate_hz, {k: view.header.meta.get("loop", {}).get(k) for k in ("Ki", "Kp", "setpoint_nm")}
    constant = False
    for r in view.commands:
        if r.kind == "set_speed":
            rate, constant = r.args["line_rate_hz"], True
        elif r.kind == "set_gains":
            gains.update({k: r.args[k] for k in gains if k in r.args})
    for a in view.actions:                                # settings taken over from the scan before
        rate = a.line_rate_hz if a.line_rate_hz is not None else rate
        gains.update({k: g for k, g in (a.gains or {}).items() if k in gains})
    done = view.lines_done
    seconds = view.t_start_s[done - 1] + view.line_duration_s[done - 1] if done else math.nan
    events = []
    for e in view.events:
        out = {"line": e.line, "what": "second tip found" if e.source == SECOND_TIP else "tip change detected"}
        if e.source == SECOND_TIP:
            b = e.tip_after.lobes[0]
            out |= {"objects_double_from_line": e.onset_line, "copy_shifted_by_nm": _num(math.hypot(b.du_nm, b.dv_nm), 0), "copy_lower_by_nm": _num(b.recess_nm, 1)}
        events.append(out)
    tip = view.tip
    by = {"agent": "the agent", "runner": "default, nobody answered"}
    real = [r for r in view.commands if not (r.kind == "continue" and r.line == 0)]
    again = next((r.args for r in real if r.kind == "rescan_result"), None)
    return {
        "name": f"scan {number}", "lines_done": done, "lines_planned": view.header.n_lines, "end": None if view.end is None else view.end.reason.replace("_", " "),
        "scan_time_s": _num(seconds, 0), "line_rate_hz": _num(rate), "speed": "constant" if constant else "planned per line" if view.actions and any(
            a.speed is not None for a in view.actions) else "constant", "gains": {k: _num(g, 3) for k, g in gains.items()},
        "events": events,
        "first_opinion": next(({"line": r.line, "decision": r.args["decision"].replace("_", " "), "reason": r.args.get("reason")} for r in real if r.kind == "suggest"), None),
        "early_lines_scanned_again": None if again is None else {k: again[k] for k in ("lines", "verdict", "text", "seconds")},
        "decisions": [{"line": r.line, "decision": r.kind.replace("_", " "), "by": by.get(r.source, r.source), "reason": r.args.get("reason")}
                      for r in real if r.kind in _DECISIONS],
        "quality_before_tip_change" if changed else "quality": _quality([q for q in view.quality if not changed or q.line < changed[0]], True),
        **({"quality_after_tip_change": _quality([q for q in view.quality if q.line >= view.events[0].line])} if changed else {}),
        "tip_radius_nm_at_end": None if tip is None else _num(tip.effective_radius_nm, 1) if changed else
        f"{tip.effective_radius_nm:g} as delivered; no change was found, so it was not measured again",
        "tip_shape_on_screen": _sources(view),
        "line_ranges": {k: None if r is None else {"first": r[0], "last": r[1], "count": r[1] - r[0] + 1} for k, r in ranges.items()},
        "lines_that_do_not_fit_their_neighbours": [m.line for m in view.messages if m.source == LINE_CHECK]}


def facts(views: list, folder) -> dict:
    views = [v for v in views if v.header is not None]
    goal = next((r for v in reversed(views) for r in reversed(v.commands) if r.kind == "set_goal"), None)
    runs = read_runs(folder)
    start = {r.kind for r in views[0].commands if r.line == 0 and r.source == "agent"} if views else set()
    hd = views[0].header if views else None
    return {
        "goal": None if goal is None else {"text": goal.args["text"], "min_quality": goal.args["min_quality"]},
        "tuning_before_the_scan": None if not runs else [{
            "trial_scans_on_a_test_patch": len(r["tried"]), "target_nm": _num(r["target_nm"], 3), "met": r["met"], "before": r["start"], "found": r["best"],
            "times_faster": _num(r["start"]["whole_scan_s"] / r["best"]["whole_scan_s"], 1)} for r in runs],
        "settings_changed_before_the_scan": sorted(start & {"set_speed", "set_gains"}),
        "size_nm": None if hd is None else [hd.n_px * hd.pixel_size_nm, hd.n_lines * hd.pixel_size_nm],
        "scans": [_scan(v, i + 1) for i, v in enumerate(views)],
        "how_to_read": "Simulated scan. Quality 0 to 1 (1 = as good as a fresh tip) and all error sizes are estimates from the recorded lines, not "
                       "comparisons with the true surface. Tip, lag and noise errors are nm rms and do not add up. The tip error says how much a "
                       "changed tip costs; without a change it is not measured, and that is not the same as zero. Uncertain lines: the change "
                       f"can have happened up to {UNCERTAIN} lines before its first sign."}


# ----------------------------------------------------------------------------------------------------------
# the text
# ----------------------------------------------------------------------------------------------------------
_NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:[.,]\d+)?")


def _numbers(x) -> list[float]:
    if isinstance(x, bool) or x is None:
        return []
    if isinstance(x, (int, float)):
        return [abs(float(x))]
    if isinstance(x, str):
        return [float(n.replace(",", ".")) for n in _NUMBER.findall(x)]
    return [n for y in (x.values() if isinstance(x, dict) else x) for n in _numbers(y)]


def check_numbers(text: str, known: dict) -> tuple[int, list[str]]:
    """Every number of the text must be a number of the facts, rounded to the digits the text gives (a % is compared as a
    fraction too). This finds invented and miscalculated numbers, not a right number in the wrong place."""
    have = np.array(_numbers(known) or [math.nan])
    found, odd = _NUMBER.findall(text), []
    for m in _NUMBER.finditer(text):
        said = m.group().replace(",", ".")
        digits = len(said.partition(".")[2])
        half = 0.5 * 10.0 ** -digits + 1e-9
        ok = np.any(np.abs(have - float(said)) <= half)
        if not ok and text[m.end():].lstrip().startswith("%"):
            ok = np.any(np.abs(100 * have - float(said)) <= half)
        if not ok and m.group() not in odd:
            odd.append(m.group())
    return len(found), odd


def save(folder, text: str, known: dict) -> dict:
    text = text.strip() if isinstance(text, str) else ""
    if not 80 <= len(text) <= MAX_CHARS:
        raise ValueError(f"the report must have 80 to {MAX_CHARS} characters, this one has {len(text)}")
    (Path(folder) / REPORT_FILE).write_text(text + "\n", encoding="utf-8")
    n, odd = check_numbers(text, known)
    return {"saved": REPORT_FILE, "numbers_in_the_text": n, "numbers_not_in_the_facts": odd}


def read(folder) -> str:
    try:
        return (Path(folder) / REPORT_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _self_check() -> int:
    import json
    import tempfile

    from copilot import contracts as c
    from copilot.mcp.runner import COMMAND_FILE, demo_scene, run_session

    known = {"a": 0.578, "b": {"c": [210, 2.1]}, "d": "size 64 nm", "e": True}
    assert check_numbers("Quality 0.58 at line 210, copy 2 nm lower, 58 % of 64 nm, lines 210-210", known) == (7, [])
    assert check_numbers("Quality 0.59 at line 211", known) == (2, ["0.59", "211"])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / COMMAND_FILE).write_text(c.dumps(c.Command("set_gains", {"Ki": 4500.0}, source="agent")) + "\n", encoding="utf-8")
        run_session(tmp, *demo_scene(n_lines=60, n_px=48, change_line=40), hold_s=0.0, speedup=None, goal={"text": "check", "min_quality": 0.75})
        views = [ScanView.from_log(p) for p in sorted(Path(tmp).glob("scan_*.jsonl"))]
        got = facts(views, tmp)
        json.dumps(got, allow_nan=False)
        scan, event = got["scans"][0], views[0].events[0]
        first = min(event.line, event.onset_line)
        r = scan["line_ranges"]
        assert (r["before_tip_change"]["last"], r["uncertain"]["first"], r["uncertain"]["last"], r["after_tip_change"]["first"], r["after_tip_change"]["last"]) == (
            first - UNCERTAIN - 1, first - UNCERTAIN, first - 1, first, 59), r
        assert sum(x["count"] for x in r.values()) == 60 and scan["gains"]["Ki"] == 4500 and scan["decisions"][0]["by"].startswith("default"), scan
        for bad in ("short", "x" * (MAX_CHARS + 1)):
            try:
                save(tmp, bad, got)
            except ValueError:
                continue
            raise AssertionError("should have been refused")
        text = f"The tip changed at line {event.line}. Lines 0 to {first - UNCERTAIN - 1} are good. " + "The rest was scanned with the changed tip. " * 2
        assert save(tmp, text, got)["numbers_not_in_the_facts"] == [] and read(tmp) == text.strip()
        assert save(tmp, text + "Quality 0.123.", got)["numbers_not_in_the_facts"] == ["0.123"]
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
