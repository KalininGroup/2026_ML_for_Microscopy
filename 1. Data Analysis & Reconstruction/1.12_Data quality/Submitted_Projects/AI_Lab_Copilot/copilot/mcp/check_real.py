"""Self-check of the session with the real parts (`python -m copilot.mcp.demo --selfcheck-real`).

Both goals of the demo through the MCP tools with a scripted client and the rule of `demo.rule`. The true change line
is used in this file only, to judge the event. That the real parts had no truth is checked in two ways:
- replay: new real parts get the header and line records of the finished log, nothing else, in this process. They
  must repeat every tracker, quality and speed record of the log.
- trap: a short scan whose world reports every access to its truth, and whose real parts are wrapped to record what
  they are handed.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.mcp.demo import GOALS, REPO, _Check, _server_parameters, rule, scan_command
from copilot.mcp.runner import RUNNER, SCAN_DEFAULTS, blind_header, blind_record, run_session

CHANGE = SCAN_DEFAULTS["real"]["change_line"]
MAX_DELAY = 60                          # lines; the demo seed needs 20
SPEEDUP = 60
TIP_MODEL: list = [None]                 # model file of the tip alarm (`--tip-model`); None: the one in use


async def _scenario(name: str, session: Path, children: list, errlog) -> dict:
    """The agent's part: tool calls only."""
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    got: dict = {"holds": [], "events": []}
    async with stdio_client(_server_parameters(session, False), errlog=errlog) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()

            async def call(tool, **arguments):
                result = await client.call_tool(tool, arguments)
                texts = [b.text for b in result.content if b.type == "text"]
                if result.isError:
                    raise RuntimeError(f"{tool} failed: {texts}")
                got["png"] = next((b.data for b in result.content if b.type == "image"), None)
                return json.loads(texts[0])

            await call("set_goal", **GOALS[name])
            children.append(subprocess.Popen(scan_command(session, "--brain", "real", "--speedup", SPEEDUP, "--hold", 30,
                                                          *(("--tip-model", TIP_MODEL[0]) if TIP_MODEL[0] else ())),
                                             cwd=REPO, stdout=errlog, stderr=errlog))
            with anyio.fail_after(100):
                while True:
                    news = await call("wait_for_event", timeout_s=30)
                    got["events"] += news["events"]
                    if news["state"] == "finished":
                        break
                    if news["state"] != "holding":
                        continue
                    status = await call("get_status")
                    status["picture"] = len(base64.b64decode(got["png"] or ""))
                    q = status["quality"]
                    decision = rule(q["alarm"], q["limited_by"])
                    got["holds"].append((status, decision))
                    await call("act", kind=decision)
                got["final"] = await call("get_status")
    return got


def _same(a, b) -> bool:
    """Equal as log records (the log holds numbers as JSON, missing ones as null)."""
    return c.to_json(a) == c.to_json(b)


def _replay(path: Path) -> tuple[dict, int]:
    """Repeat what the real parts did from the log's header and line records alone."""
    from copilot.log import LogFollower
    from copilot.mcp.real import real_parts

    records = LogFollower(path).poll()
    header = next(r for r in records if isinstance(r, c.ScanHeader))
    by = {kind: {r.line: r for r in records if isinstance(r, kind)}
          for kind in (c.LineRecord, c.TrackerRecord, c.QualityRecord, c.Action)}
    make_estimator, quality, planner = real_parts(TIP_MODEL[0])
    seen = blind_header(header)
    est = make_estimator(seen)
    for part in (est, quality, planner):
        part.reset(seen)
    ok, last = {"tip and events": True, "quality": True, "speed": True}, None
    for line in range(len(by[c.LineRecord])):
        plan, logged = planner.plan(line, last), by[c.Action][line]
        ok["speed"] &= math.isclose(plan.line_rate_hz, logged.line_rate_hz) and np.allclose(plan.speed, logged.speed, rtol=1e-5)
        last = blind_record(by[c.LineRecord][line])
        tr = est.step(last)
        q = by[c.QualityRecord][line]
        planner.observe(tr)
        ok["tip and events"] &= _same(tr, by[c.TrackerRecord][line])
        ok["quality"] &= _same(quality(last, tr, q.goal, header.nominal_tip), q)
    return ok, len(by[c.LineRecord])


def _trap(folder: Path) -> tuple[dict, str]:
    from copilot.mcp.real import real_parts, real_scene

    touched, handed = [], []

    class Trap(dict):
        def __getattribute__(self, name):
            touched.append(name)
            return super().__getattribute__(name)

        def __getitem__(self, key):
            touched.append(key)
            return super().__getitem__(key)

    class Watched:
        def __init__(self, part):
            self.part, self.name = part, part.name

        def __getattr__(self, name):
            return getattr(self.part, name)

        def reset(self, header):
            handed.append(header)
            self.part.reset(header)

        def step(self, rec):
            handed.append(rec)
            return self.part.step(rec)

        def __call__(self, rec, tr, goal, nominal):
            handed.extend((rec, tr, goal, nominal))
            return self.part(rec, tr, goal, nominal)

        def plan(self, line, last):
            handed.extend((line, last))
            return self.part.plan(line, last)

        def observe(self, tr):
            handed.append(tr)
            self.part.observe(tr)

    scene = real_scene(n_lines=80, n_px=128, change_line=40)

    def make_world(i):
        world = scene(i)
        world.world.truth = Trap(surface="truth")
        return world

    make_estimator, quality, planner = real_parts(TIP_MODEL[0])

    def watched_estimator(seen):
        handed.append(seen)
        return Watched(make_estimator(seen))

    run_session(folder, make_world, watched_estimator, Watched(quality), Watched(planner), blind=True, hold_s=0.0,
                speedup=None)
    kinds = {type(x) for x in handed}
    headers = [x for x in handed if isinstance(x, c.ScanHeader)]
    lines = [x for x in handed if isinstance(x, c.LineRecord)]
    trap_works = Trap(surface="truth")["surface"] == "truth" and touched.pop() == "surface"
    return {"truth never touched": not touched, "trap works": trap_works,
            "only headers, lines, tracker records and the goal": kinds == {
                c.ScanHeader, c.LineRecord, c.TrackerRecord, c.TipParams, float, int, type(None)},
            "no seed, no simulator parameters": all(
                h.scan_seed is None and h.source == "blind" and set(h.meta) <= {"loop"}
                and set(h.meta.get("loop", {})) <= {"setpoint_nm"} for h in headers),
            "no simulator diagnostics": all(set(r.diag) <= {"setpoint_nm"} for r in lines)}, \
        f"80 lines: {len(handed)} objects handed over, of types {', '.join(sorted(k.__name__ for k in kinds))}"


def _check_second_tip(check: _Check, folder: Path) -> None:
    """The scene with a double tip: one report, nothing on the fresh tip, and what follows from it."""
    from copilot.mcp.real import double_tip, real_parts, real_scene
    from copilot.viewer.check_session import text_problems
    from copilot.viewer.scan_view import SECOND_TIP, ScanView
    from copilot.viewer.session import Session as Shown
    from copilot.viewer.session_figure import SessionFigure, truth_frame
    from copilot.viewer.tip_compare import TipRemover, image_error_nm, tip_error_nm, write_truth

    make = real_scene(seed=0, tip_after=double_tip(0))
    for i, name in ((0, "double"), (1, "fresh")):
        run_session(folder / name, lambda _: make(i), *real_parts(TIP_MODEL[0]), blind=True, hold_s=0.0, speedup=None, decide_after=64,
                    goal={"text": "self-check", "min_quality": 0.75})
    v, fresh = (ScanView.from_log(folder / name / "scan_000.jsonl") for name in ("double", "fresh"))
    tips, surface = make.truth(0)
    truth = write_truth(folder / "double" / "truth_000.json", tips, surface)
    ours = [e for e in v.events if e.source == SECOND_TIP]
    line, first = (ours[0].line, ours[0].onset_line) if ours else (511, 511)
    held = [r for r in v.commands if r.kind == "hold" and any("double_tip" in x for x in r.args["reasons"])]
    graded = next((q for q in v.quality if q.line >= line and q.tip is not None), None)
    error, nominal = (tip_error_nm(t, tips[-1], 1.0, truth.depth_nm) for t in (v.tips[-1], c.NOMINAL_TIP))
    remover, grown = TipRemover(), ScanView()             # as the viewer does it: line by line
    from copilot.log import read_log
    for r in read_log(folder / "double" / "scan_000.jsonl"):
        grown.update([r])
        if isinstance(r, c.QualityRecord) and r.line % 8 == 7:
            image = remover.update(grown)
    ok = np.allclose(image, TipRemover().update(v), equal_nan=True)
    bare = ScanView()
    bare.update([v.header])
    bare.height_trace[:], bare.lines_done, bare.tips = v.height_trace, v.lines_done, [c.NOMINAL_TIP] * v.lines_done
    got, without = (image_error_nm(z, surface, CHANGE, 512) for z in (image, TipRemover().update(bare)))
    shown, pic = Shown.load(folder / "double"), SessionFigure()
    pic.draw(shown)
    page = truth_frame(shown, truth)
    problems = text_problems(pic) + text_problems(page)
    replayed, n = _replay(folder / "double" / "scan_000.jsonl")
    check("second tip", {
        "no kind from the tip alarm": all(e.kind == "unknown" for e in v.events if e.source != SECOND_TIP),
        "reported once, after the change": len(ours) == 1 and line > CHANGE, "dated back": CHANGE <= first <= line,
        "nothing on the fresh tip": not any(e.source == SECOND_TIP for e in fresh.events), "one hold, with the finding": len(held) == 1 and sum(r.kind == "hold" for r in v.commands) == 1,
        "tip better than the fresh one": error < 0.2 * nominal, "graded": graded is not None and graded.tip < 0.75,
        "error sizes": all(f"budget_{k}" in pic.texts for k in ("tip", "lag", "noise")) and v.quality[-1].parts["tip_error_nm"] > 0.5
        and 0 < v.quality[-1].parts["line_noise_nm"] < 0.06,
        "image better than with the fresh tip": got < 0.8 * without, "line by line as all at once": ok,
        "on screen": "tip_second" in pic.texts and pic.texts["noticed_main"] == "Second tip found", "layout": not problems,
        **{f"{k} repeated from the log": x for k, x in replayed.items()}},
        f"change at line {CHANGE}, reported at {line}, dated {first}, held before line {held[0].line if held else None}; tip error {error:.2f} nm, fresh tip "
        f"{nominal:.2f}; image error {got:.2f} nm, fresh tip removed {without:.2f}" + (f" ({problems[0]})" if problems else ""))


def _check_odd_line(check: _Check, folder: Path) -> None:
    """2 nm added to both passes of one line: one warning, the grades stay as they are; without the fault no warning."""
    from copilot.mcp.real import real_parts, real_scene
    from copilot.viewer.check_session import text_problems
    from copilot.viewer.scan_view import LINE_CHECK
    from copilot.viewer.session import Session as Shown
    from copilot.viewer.session_figure import SessionFigure

    class Faulty:
        def __init__(self, world, line):
            self.world, self.header, self.line = world, world.header, line

        def step(self, action=None):
            rec = self.world.step(action)
            if rec is None or rec.line != self.line:
                return rec
            return dataclasses.replace(rec, height_trace=rec.height_trace + 2.0, height_retrace=rec.height_retrace + 2.0)

    views, texts, problems = {}, {}, []
    for name, line in (("fault", 120), ("none", -1)):
        run_session(folder / name, lambda _: Faulty(real_scene(seed=3)(1), line), *real_parts(),
                    blind=True, hold_s=0.0, speedup=None, goal={"text": "self-check", "min_quality": 0.75})
        shown, pic = Shown.load(folder / name), SessionFigure()
        pic.draw(shown)
        views[name], texts[name] = shown.views[0], dict(pic.texts)
        problems += text_problems(pic)
    told = {k: [m.line for m in v.messages if m.source == LINE_CHECK] for k, v in views.items()}
    grades = [v.quality[-1].parts["combined"] for v in views.values()]
    check("odd line", {"the line is named": told["fault"] == [120], "no warning without a fault": told["none"] == [],
                       "grade hardly changed": abs(grades[0] - grades[1]) < 0.02, "on screen": "odd_lines" in texts["fault"] and "odd_lines" not in texts["none"],
                       "no tip event": not views["fault"].events, "layout": not problems},
          f"2 nm added to line 120: warnings {told['fault']}, without it {told['none']}; quality {grades[0]:.3f} against {grades[1]:.3f}"
          + (f" ({problems[0]})" if problems else ""))


async def _whole_session(session: Path, children: list, errlog) -> dict:
    """Tuning, start, first opinion, rescan, exchange and report through the MCP tools, double-tip scene."""
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    got: dict = {}
    async with stdio_client(_server_parameters(session, False), errlog=errlog) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()

            async def call(tool, **arguments):
                result = await client.call_tool(tool, arguments)
                if result.isError:
                    raise RuntimeError(f"{tool} failed: {result.content[0].text}")
                return json.loads(result.content[0].text)

            await call("set_goal", **GOALS["high-quality"])
            children.append(subprocess.Popen(scan_command(session, "--brain", "real", "--speedup", 20, "--hold", 60, "--wait-start", 90, "--decide-after", 64,
                                                          "--tip-after", "double", "--seed", 6), cwd=REPO, stdout=errlog, stderr=errlog))
            with anyio.fail_after(150):
                got["start"] = await call("wait_for_event", timeout_s=60)
                got["tuned"] = await call("tune_settings")
                for command in got["tuned"]["to_apply"]:
                    await call("act", **command)
                await call("act", kind="continue", reason="As good, but faster.")
                got["events"] = []
                while True:
                    news = await call("wait_for_event", timeout_s=30)
                    got["events"] += news["events"]
                    if news["state"] == "finished":
                        break
                    if "hold_planned" in news and "rescan" not in got:
                        await call("act", kind="suggest", args={"decision": "exchange_tip"}, reason="First opinion.")
                        got["rescan"] = await call("act", kind="rescan")
                        again = await client.call_tool("act", {"kind": "rescan"})
                        got["twice"] = again.isError and "already done" in again.content[0].text
                    if news["state"] == "holding":
                        await call("act", kind="exchange_tip", reason="Two copies of every object.")
                got["facts"] = await call("get_report_facts")
                a, b = got["facts"]["scans"]
                got["report"] = await call("save_report", text=f"## Result\nUse scan 2, quality {b['quality']['quality']}, for the sizes. "
                                           f"In scan 1 the lines up to {a['line_ranges']['before_tip_change']['last']} are good.\n\n## What happened\n"
                                           f"The tip changed; a second tip was found at line {a['events'][-1]['line']}, so I exchanged it.")
    return got


def _check_whole_session(check: _Check, session: Path, children: list, errlog) -> None:
    import anyio
    from copilot.viewer.check_session import text_problems
    from copilot.viewer.session import Session as Shown, Playback, story
    from copilot.viewer.session_pages import report_frame, setup_frame
    from copilot.viewer.session_play import _frames
    from copilot.viewer.session_figure import SessionFigure, height_limits

    session.mkdir()
    got = anyio.run(_whole_session, session, children, errlog)
    shown = Shown.load(session)
    first, last = shown.views
    tuned, facts = got["tuned"]["found"]["settings"], got["facts"]
    rows = {r["row"]: r for r in story(shown)}
    pages = [setup_frame(shown, session), report_frame(shown, session)]
    problems = [x for page in pages for x in text_problems(page)]
    playback = Playback(session, **Playback.SHORT, seconds=45)
    phases = [m.phase for m, _ in _frames(playback, SessionFigure(limits=height_limits(playback.full)), 2)]
    playback, pic = Playback(session, **Playback.SHORT, seconds=45), SessionFigure(limits=height_limits(shown))
    for m in playback.moments(2):
        if m.phase == "decided":
            pic.draw(playback.session, scan=m.scan, phase=m.phase)
            held = dict(pic.texts)
            problems += text_problems(pic)
            break
    ranges = facts["scans"][0]["line_ranges"]
    check("whole session", {
        "told that it can start": got["start"]["events"][0]["type"] == "ready_to_start" and got["start"]["hold"]["reasons"] == ["start"],
        "settings from line 0": first.actions[0].line == 0 and first.actions[0].line_rate_hz == tuned["line_rate_hz"] and first.actions[0].gains["Ki"] == tuned["Ki"],
        "kept after the exchange": last.actions[0].line_rate_hz == tuned["line_rate_hz"], "faster": got["tuned"]["times_faster"] > 1.5,
        "rescan finds the second tip": got["rescan"]["result"]["verdict"] == "doubled", "only once": got["twice"], "heights only in the log": "heights" not in got["rescan"]["result"] and "heights" not in json.dumps(facts),
        "rescanned lines on screen": "rescan_again" in held,
        "second tip still found": any(e["what"] == "second tip found" for e in facts["scans"][0]["events"]),
        "good lines end before the change": ranges["before_tip_change"]["last"] < CHANGE and ranges["after_tip_change"]["first"] <= CHANGE + MAX_DELAY,
        "fresh scan clean": facts["scans"][1]["line_ranges"]["after_tip_change"] is None and facts["scans"][1]["quality"]["quality"] > 0.75,
        "numbers of the report checked": got["report"]["numbers_in_the_text"] > 4 and not got["report"]["numbers_not_in_the_facts"],
        "reason on screen": rows["decision"]["quote"] == "Two copies of every object." and "scanned again" in rows["noticed"]["detail"] or not last.events,
        "pages": phases[0] == "setup" and phases.index("report") > phases.index("compare") and abs(len(phases) / 2 - 45) < 2 and not pages[1].texts["report_cut"],
        "layout": not problems},
        f"tuned from {got['tuned']['present']['whole_scan_s']} to {got['tuned']['found']['whole_scan_s']} s per scan; {got['rescan']['result']['text']} Report with "
        f"{got['report']['numbers_in_the_text']} numbers" + (f" ({problems[0]})" if problems else ""))


def _check_scenario(check: _Check, name: str, got: dict, session: Path) -> None:
    from copilot.viewer.scan_view import ScanView

    high = name == "high-quality"
    views = [ScanView.from_log(p) for p in sorted(session.glob("scan_*.jsonl"))]
    first, last = views[0], views[-1]
    ends = [v.end.reason if v.end else None for v in views]
    line = first.events[0].line if first.events else -1
    check(f"{name}: event", {
        "found": bool(first.events), "not before the true change": line >= CHANGE,
        f"at most {MAX_DELAY} lines late": 0 <= line - CHANGE <= MAX_DELAY, "only one": len(first.events) == 1,
        "client told": [e["line"] for e in got["events"] if e["type"] == "tip_event" and e["scan"] == 0] == [line]},
        f"true change at line {CHANGE}, event at line {line}, kind " + ", ".join(e.kind for e in first.events))

    src = got["final"]["sources"]
    check(f"{name}: sources", {k: "real: " in str(src[k]) for k in ("tip", "quality", "speed")}
          | {"no truth access logged": src["can_read_simulated_truth"] is False}, f"tip = {src['tip']}; ...")

    holds, decisions = [h for h, _ in got["holds"]], [d for _, d in got["holds"]]
    at_event = holds[0] if holds else {"quality": {}, "tip": {}, "picture": 0}
    check(f"{name}: at the event", {
        "no number yet": at_event["quality"].get("combined", 0) is None and at_event["quality"].get("tip", 0) is None,
        "reason given": "needed since" in at_event["quality"].get("state", ""),
        "old tip not shown as current": at_event["tip"].get("radius_nm", 0) is None, "picture": at_event["picture"] > 20000},
        f"status says: {at_event['quality'].get('state')}")

    after = [q for q in first.quality if q.line > line and q.tip is not None]
    tip = first.tips[after[0].line] if after else None
    check(f"{name}: after the event", {
        "tip estimated": tip is not None and tip.radius_nm > 2 * c.NOMINAL_TIP.radius_nm, "tip graded": bool(after),
        "limited by the tip": bool(after) and after[0].parts["limited_by"] == "tip"},
        "no tip grade" if not after else f"line {after[0].line}: radius {tip.radius_nm:.1f} nm, tip grade {after[0].tip}, "
        f"within {after[0].general}, combined {after[0].parts['combined']} against {after[0].goal}")

    resume = after[0].line + 1 if after else line + 2
    went_on = first.lines_done > resume                   # a tip exchange ends the scan before the plan can resume
    profiles = [a.speed for a in first.actions if line < a.line < resume]
    then = next((a.speed for a in first.actions if a.line == resume), None)
    check(f"{name}: speed", {
        "planned every line": all(len(v.actions) == v.lines_done for v in views),
        "frozen around the event": len(profiles) > 2 and all(np.array_equal(profiles[0], p) for p in profiles),
        "goes on unless the tip was exchanged": went_on != high}
          | ({"planned again": then is not None and not np.array_equal(profiles[0], then)} if went_on else {}),
        f"one speed profile from line {line + 1} to {resume - 1}, then "
        + ("planned again" if went_on else "the tip was exchanged"))

    parts = {"first decision is continue": decisions[:1] == ["continue"],
             "client saw the ends": [e["reason"] for e in got["events"] if e["type"] == "scan_end"] == ends,
             "no hold ran out": not any(r.kind == "hold_end" and r.args["by"] != "command" for v in views
                                         for r in v.commands if r.source == RUNNER)}
    grades = holds[-1]["quality"] if holds else {}
    if high:
        parts["status shows noise and lag grade"] = all(isinstance(grades.get(k), float) for k in ("noise_grade", "lag_grade"))
        fresh = last.tips[0] == last.header.nominal_tip and not last.events and last is not first
        parts |= {"alarm, then exchange": decisions == ["continue", "exchange_tip"], "two scans": ends == [
            "tip_exchange", "complete"], "reset tracker, fresh tip": fresh, "second scan whole":
            last.lines_done == last.header.n_lines, "second scan scored": last.quality[-1].parts["combined"] is not None,
            "second scan without an alarm": not any(q.alarm for q in last.quality)}
    else:
        parts |= {"always continue": set(decisions) == {"continue"}, "one whole scan": ends == ["complete"]
                  and first.lines_done == first.header.n_lines, "no alarm": not any(q.alarm for q in first.quality)}
    q = last.quality[-1]
    check(f"{name}: outcome", parts, f"decisions {', '.join(decisions)}; scans ended {', '.join(map(str, ends))}; last "
                                     f"scan ends with quality {q.parts['combined']} (minimum {q.goal})")

    for path in sorted(session.glob("scan_*.jsonl")):
        t = time.perf_counter()
        ok, n = _replay(path)
        check(f"{name}: no truth, {path.stem}", {**ok, "not empty": n > 100}, f"the real parts repeat all {n} tracker, "
              f"quality and speed records from the log alone, {1e3 * (time.perf_counter() - t) / max(n, 1):.0f} ms per line")


def _check_withheld(check: _Check) -> None:
    """After an event of kind double tip or debris there is no tip grade, the reason is given, and no alarm follows. After one of
    unknown kind, as the tip alarm gives it, there is a grade, unless the estimated tip looks fresh."""
    from copilot.mcp.real import SegmentQuality, real_scene

    world = real_scene(n_lines=90, n_px=128, change_line=40)(0)
    lines = [blind_record(world.step()) for _ in range(90)]
    blunt, seen, ok = c.TipParams(radius_nm=15.0), {}, {}
    for kind in c.CLASSES[1:]:
        quality = SegmentQuality()
        quality.reset(blind_header(world.header))
        probs = tuple(0.6 if k == kind else 0.1 for k in c.CLASSES)   # what the tracker would say after the event
        for rec in lines:
            event = (c.TipEvent(line=0, kind=kind),) if rec.line == 0 else ()
            q = quality(rec, c.TrackerRecord(rec.line, 1.0, probs, tip=blunt, tip_confidence=0.9, segment=1, events=event), 0.6,
                        world.header.nominal_tip)
        seen[kind] = q
        if kind in ("double_tip", "debris_pickup"):
            ok[kind] = (q.tip is None and not q.alarm and f"kind {kind}" in q.parts["tip_state"]
                        and any(kind in m.text and m.level == "warning" for m in quality.pop_messages()))
        else:
            ok[kind] = q.tip is not None and q.alarm and q.parts["tip_state"] == "assessed"
    for name, tip in (("unknown", blunt), ("unknown, tip looks fresh", c.TipParams(radius_nm=2.2))):
        quality = SegmentQuality()
        quality.reset(blind_header(world.header))
        for rec in lines:
            event = (c.TipEvent(line=0),) if rec.line == 0 else ()
            q = quality(rec, c.TrackerRecord(rec.line, 1.0, tip=tip, tip_confidence=0.9, segment=1, events=event), 0.6, world.header.nominal_tip)
        seen[name] = q
        ok[name] = (q.tip is not None and q.alarm) if tip == blunt else (q.tip is None and q.parts["combined"] is None
                                                                      and "shows no damage" in q.parts["tip_state"])
    check("tip grade withheld", ok, "same data and tip, only the kind differs: " + ", ".join(
        f"{k} {'none' if q.tip is None else format(q.tip, '.2f')}" for k, q in seen.items()))


def selfcheck_real(tip_model: str | None = None) -> int:
    import anyio

    TIP_MODEL[0] = tip_model

    import copilot.official.scoring  # noqa: F401  (sets the BLAS DLL folder on Windows)

    t0 = time.perf_counter()
    check = _Check()
    children: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(prefix="copilot_real_", ignore_cleanup_errors=True) as tmp:
        err_path = Path(tmp) / "stderr.txt"
        with open(err_path, "w", encoding="utf-8") as errlog:
            try:
                check("trap", *_trap(Path(tmp) / "trap"))
                _check_withheld(check)
                _check_second_tip(check, Path(tmp) / "second")
                _check_odd_line(check, Path(tmp) / "odd")
                _check_whole_session(check, Path(tmp) / "whole", children, errlog)
                for name in GOALS:
                    session = Path(tmp) / name
                    session.mkdir()
                    t = time.perf_counter()
                    got = anyio.run(_scenario, name, session, children, errlog)
                    print(f"     {name}: scenario took {time.perf_counter() - t:.0f} s (speed-up {SPEEDUP})", flush=True)
                    _check_scenario(check, name, got, session)
            except Exception as err:
                check("run", {repr(err): False}, "a scenario broke off")
                import traceback
                traceback.print_exc()
            for p in children:
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
            codes = [p.returncode for p in children]
            check("processes", {"scan processes ended cleanly": codes == [0, 0, 0]}, f"scan processes returned {codes}")
        if check.fails:
            print("----- output of the child processes\n" + err_path.read_text(encoding="utf-8", errors="replace"))
    print(f"     {time.perf_counter() - t0:.0f} s")
    if check.fails:
        print(f"FAILED: {', '.join(check.fails)}")
        return 1
    print("all checks passed")
    return 0
