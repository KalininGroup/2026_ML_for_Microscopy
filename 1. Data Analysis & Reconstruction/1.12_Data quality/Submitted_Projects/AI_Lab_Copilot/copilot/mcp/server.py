"""MCP server of the scan co-pilot: seven tools over stdio, working on a session folder and nothing else.

    conda run --no-capture-output -n microhack python -m copilot.mcp.server --session FOLDER      (repo root)

The folder comes from `--session` or the environment variable COPILOT_SESSION. The server reads the scan logs
and appends to the command file; the scan itself is another process (`copilot.mcp.runner`) that runs on without
this one. The tuning step computes in a thread of this process. Only the protocol reaches stdout: `_guard_stdout` sends everything else to stderr.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

import anyio
from mcp.server.fastmcp import FastMCP, Image
from pydantic import Field

from copilot import contracts as c
from copilot.log import LogFollower
from copilot.mcp import report
from copilot.mcp.runner import COMMAND_FILE, DECISIONS, RUNNER, START, check_command
from copilot.viewer.scan_view import ScanView

__all__ = ["Session", "build_server", "main"]

ENV_SESSION = "COPILOT_SESSION"
ACTIONS = ("continue", "stop", "exchange_tip", "suggest", "rescan", "set_speed", "set_gains")
MAX_WAIT_S = 300.0
_POLL_S = 0.1
_RESCAN_WAIT_S = 90.0
_EFFECT_WAIT_S = 4.0                    # how long a command call waits to see its command in the log


def _num(x, digits: int = 3):
    return None if x is None or not math.isfinite(x) else round(float(x), digits)


# ----------------------------------------------------------------------------------------------------------
# the session folder as this server sees it
# ----------------------------------------------------------------------------------------------------------
class Session:
    """State rebuilt from the logs. `refresh()` reads what is new; `news` lists every tip event, quality alarm
    and scan end in log order, and `delivered` is how many of them `take_news` has handed out."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.followers: list[LogFollower] = []
        self.views: list[ScanView] = []
        self.news: list[dict] = []
        self.delivered = 0
        self.holding: dict | None = None
        self.last_hold: dict | None = None
        self.planned: dict | None = None                  # a hold put off until the new tip is measured
        self.goal: dict | None = None
        self.by_id: dict[str, c.Command] = {}             # commands that took effect, by their id
        self.tracker: c.TrackerRecord | None = None       # the latest one of the current scan
        self.rescan: dict | None = None                   # latest result in the current scan
        self._alarm = False
        self.t_record = time.monotonic()

    # reading ------------------------------------------------------------------------------------------------
    def refresh(self) -> None:
        while True:
            if self.followers:
                self._apply(len(self.views) - 1, self.followers[-1].poll())
            path = self.folder / f"scan_{len(self.followers):03d}.jsonl"
            if (self.views and self.views[-1].end is None) or not path.exists():
                return
            follower = LogFollower(path)
            records = follower.poll()
            if not records:                               # created a moment ago, header not written yet
                return
            self.followers.append(follower)
            self.views.append(ScanView())
            self._alarm, self.tracker, self.rescan = False, None, None
            self._apply(len(self.views) - 1, records)

    def _apply(self, i: int, records: list) -> None:
        if not records:
            return
        self.t_record = time.monotonic()
        self.views[i].update(records)
        for r in records:
            if isinstance(r, c.TipEvent):
                self.news.append({"type": "tip_event", "scan": i, "line": r.line, "first_changed_line": r.onset_line,
                                  "kind": r.kind, "confidence": _num(r.confidence)})
            elif isinstance(r, c.TrackerRecord):
                self.tracker = r
            elif isinstance(r, c.QualityRecord):
                if r.alarm and not self._alarm:
                    self.news.append({"type": "quality_alarm", "scan": i, "line": r.line, "tip_quality": _num(r.tip),
                                      "general_quality": _num(r.general), "min_quality": _num(r.goal),
                                      **({"limited_by": r.parts["limited_by"]} if "limited_by" in r.parts else {})})
                self._alarm = r.alarm
            elif isinstance(r, c.ScanEnd):
                self.news.append({"type": "scan_end", "scan": i, "lines_done": r.lines_done, "reason": r.reason})
                self.holding = self.planned = None
            elif isinstance(r, c.Command):
                if r.source == RUNNER and r.kind == "hold_planned":
                    self.planned = r.args
                elif r.source == RUNNER and r.kind == "hold":
                    if self.planned:                      # its tip event was told long ago: wake the agent
                        self.news.append({"type": "decision_needed", "scan": i, "line": r.line, "reasons": r.args["reasons"]})
                        self.planned = None
                    self.holding = dict(r.args, before_line=r.line)
                    if r.args["reasons"] == [START]:
                        self.news.append({"type": "ready_to_start", "scan": i})
                elif r.source == RUNNER and r.kind == "rescan_result":
                    self.rescan = {k: a for k, a in r.args.items() if k != "heights"}
                elif r.source == RUNNER and r.kind == "hold_end":
                    self.last_hold = {**(self.holding or {}), "ended_by": r.args.get("by")}
                    self.holding = None
                elif r.kind == "set_goal":
                    self.goal = {k: r.args.get(k) for k in ("text", "min_quality")}
                if "id" in r.args:
                    self.by_id[r.args["id"]] = r

    @property
    def view(self) -> ScanView | None:
        """The current scan (its header has arrived), or None before the first scan."""
        return next((v for v in reversed(self.views) if v.header is not None), None)

    @property
    def state(self) -> str:
        if self.view is None:
            return "no_scan_yet"
        end = self.views[-1].end
        if end is not None:
            return "restarting" if end.reason == "tip_exchange" else "finished"
        return "holding" if self.holding else "scanning"

    def take_news(self) -> list[dict]:
        new, self.delivered = self.news[self.delivered:], len(self.news)
        return new

    def summary(self) -> dict:
        """The short state that goes with every answer."""
        out: dict[str, Any] = {"state": self.state}
        if self.view is not None:
            out.update(scan=len(self.views) - 1, lines_done=self.views[-1].lines_done,
                       lines_total=self.view.header.n_lines)
        if self.planned:
            out["hold_planned"] = {k: self.planned[k] for k in ("before_line", "at_latest", "reasons")}
            if not any(r.kind == "suggest" for r in self.views[-1].commands):
                out["hold_planned"]["please"] = ("say first what you would do if you had to decide now: act with kind suggest and args "
                                                 '{"decision": "exchange_tip"} or {"decision": "continue"} and a reason; it is only noted')
        if self.holding:
            h = self.holding
            out["hold"] = {"before_line": h["before_line"], "reasons": h["reasons"],
                           "seconds_left": _num(max(h["until_unix"] - time.time(), 0.0), 1),
                           "then": h["default"]}
            if h["reasons"] == [START]:
                out["hold"]["please"] = ("nothing is scanned yet: choose the settings for the operator's goal (tune_settings), apply them with "
                                         "act set_speed and act set_gains, then act continue starts the scan")
        if self.state == "finished" and not report.read(self.folder):
            out["please"] = "write the report for the operator: get_report_facts, then save_report"
        return out

    @property
    def ready_to_start(self) -> bool:
        return bool(self.holding) and self.holding["reasons"] == [START]

    def status(self) -> dict:
        out = self.summary()
        if self.view is None:
            out["note"] = ("no scan log in the session folder yet; start the scan process"
                           if self.folder.is_dir() else f"the session folder does not exist: {self.folder}")
            return out
        v, i = self.view, len(self.views) - 1
        hd, loop = v.header, v.header.meta.get("loop", {})
        rate, gains = hd.line_rate_hz, {k: loop.get(k) for k in ("Ki", "Kp", "setpoint_nm")}
        for a in v.actions:
            rate = a.line_rate_hz if a.line_rate_hz is not None else rate
            gains.update({k: g for k, g in (a.gains or {}).items() if k in gains})
        out["scan_info"] = {"scan_id": hd.scan_id, "size_nm": [hd.n_px * hd.pixel_size_nm, hd.n_lines * hd.pixel_size_nm],
                            "pixel_size_nm": hd.pixel_size_nm, "line_rate_hz": _num(rate), "gains": gains,
                            "simulated": hd.source == "afm_sim",
                            "seconds_since_last_record": _num(time.monotonic() - self.t_record, 1)}
        if v.end is not None:
            out["scan_info"]["end_reason"] = v.end.reason
        out["goal"] = self.goal
        out["tip"] = self._tip(v, self.tracker)
        q = v.quality[-1] if v.quality else None
        out["quality"] = None if q is None else {
            "line": q.line, "tip": _num(q.tip), "general": _num(q.general), "min_quality": _num(q.goal),
            "alarm": q.alarm}
        if q is not None and "combined" in q.parts:
            p = q.parts
            out["quality"].update(combined=_num(p["combined"]), limited_by=p["limited_by"], state=p["state"],
                                  tip_state=p["tip_state"], error_within_lines_nm=p.get("within_error_nm"),
                                  noise_grade=p.get("noise_grade"), lag_grade=p.get("lag_grade"),
                                  from_line=p["first_line"], scored_at_line=p.get("scored_at"))
            if v.events and q.tip is not None and hd.meta.get("truth_access") is False:
                out["quality"]["tip_note"] = ("estimate from the tracked tip; after real damage it is often too good, so "
                                              "treat it as an upper limit")
        out["sources"] = {"tip": hd.meta.get("estimator"), "quality": hd.meta.get("quality"),
                          "speed": "constant line rate set by command" if any(r.kind == "set_speed" for r in v.commands)
                          else hd.meta.get("speed"), "can_read_simulated_truth": hd.meta.get("truth_access")}
        out["events"] = list(self.news)
        if self.rescan is not None:
            out["rescan"] = self.rescan
        out["last_hold_ended_by"] = None if self.last_hold is None else self.last_hold["ended_by"]
        out["commands_in_this_scan"] = [
            {"line": r.line, "kind": r.kind, "by": r.source,
             "args": {k: a for k, a in r.args.items() if k not in ("id", "scan", "hold")}}
            for r in v.commands if r.kind not in ("hold", "hold_planned", "hold_end", "rescan_result")][-8:]
        out["messages"] = [{"line": m.line, "level": m.level, "text": m.text} for m in v.messages[-4:]]
        return out

    @staticmethod
    def _tip(v: ScanView, tracker: c.TrackerRecord | None) -> dict | None:
        if tracker is None:
            return None
        tip, nom, last = tracker.tip, v.header.nominal_tip, tracker.line
        if tip is None:                                   # ScanView.tip would give the tip before the event
            return {"line": last, "radius_nm": None, "note": "the tip has changed and its new shape is not estimated yet"}
        return {"line": last, "radius_nm": _num(tip.effective_radius_nm), "confidence": _num(tracker.tip_confidence),
                "half_angle_deg": _num(tip.half_angle_deg),
                "extra_contacts": [{"offset_x_nm": _num(b.du_nm), "offset_y_nm": _num(b.dv_nm),
                                    "below_apex_nm": _num(b.recess_nm), "radius_nm": _num(b.radius_a_nm)}
                                   for b in tip.lobes],
                "against_nominal": {"changed": tip != nom, "nominal_radius_nm": _num(nom.effective_radius_nm),
                                    "radius_change_nm": _num(tip.effective_radius_nm - nom.effective_radius_nm),
                                    "extra_contacts": len(tip.lobes) - len(nom.lobes)}}

    def picture(self) -> bytes | None:
        """PNG of the viewer's figure for the current scan."""
        if self.view is None:
            return None
        from copilot.viewer.replay import draw            # matplotlib: only when a picture is wanted

        buf = io.BytesIO()
        draw(self.view).savefig(buf, format="png", dpi=90)
        return buf.getvalue()

    # writing ------------------------------------------------------------------------------------------------
    def send(self, kind: str, args: dict | None, source: str = "agent") -> str:
        """Check a command against the current state, append it to the command file; returns its id."""
        self.refresh()
        state = self.state
        if not self.folder.is_dir():
            raise ValueError(f"the session folder does not exist: {self.folder}")
        if state == "finished":
            raise ValueError(f"the session is over (last scan: {self.views[-1].end.reason}); start a new scan process")
        if state == "no_scan_yet" and kind != "set_goal":
            raise ValueError(f"no scan is running yet, so there is nothing to {kind}; only the goal can be set now")
        if args is not None and isinstance(args, dict) and {"id", "scan", "hold"} & set(args):
            raise ValueError("id, scan and hold are set by the server, leave them out")
        args = check_command(kind, args, None if self.view is None else self.view.header)
        if kind == "continue":
            if state != "holding":
                raise ValueError(f"the scan is not holding (state: {state}), so there is nothing to continue")
            args["hold"] = self.holding["hold"]
        if kind != "set_goal":
            args["scan"] = len(self.views) - 1
        args["id"] = uuid.uuid4().hex[:8]
        data = (c.dumps(c.Command(kind, args, source=source)) + "\n").encode("utf-8")
        with open(self.folder / COMMAND_FILE, "ab", buffering=0) as f:        # one write, so lines stay whole
            f.write(data)
        return args["id"]

    def outcome(self, ident: str) -> dict | None:
        """What became of a command: {"effect": "in force", ...}, {"effect": "refused", ...} or None (pending)."""
        self.refresh()
        cmd = self.by_id.get(ident)
        if cmd is not None:
            return {"effect": "in force", "from_line": cmd.line}
        for v in self.views:
            for m in v.messages:
                if f"[id {ident}]" in m.text:
                    return {"effect": "refused", "reason": m.text}
        return None


# ----------------------------------------------------------------------------------------------------------
# the tools
# ----------------------------------------------------------------------------------------------------------
INSTRUCTIONS = """You assist an atomic force microscope (AFM) scan that is running in another process. The scan \
goes line by line, a tracker follows the shape of the tip, and the scan holds by itself when the tip changes or \
the quality falls below the operator's minimum. Typical loop: set_goal once with what the operator wants, then \
wait_for_event. On "ready_to_start" the scan waits for its settings: tune_settings, apply them with act, then act continue. \
When the scan holds later, look at get_status and its picture and judge whether this damage matters for what the operator wants to \
measure, then decide with act (exchange_tip, continue or stop) and give the reason; repeat until the state is "finished". \
If an answer has hold_planned, the scan first goes on to measure the changed tip and then holds for your decision: note your \
first suggestion at once (act, kind suggest), then call wait_for_event again. A hold ends by itself after its hold time, so \
decide promptly. At the end write the report: get_report_facts, then save_report."""


def build_server(session: Session) -> FastMCP:
    server = FastMCP("scan-copilot", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool(structured_output=False)
    async def get_status() -> list:
        """Current state of the AFM scan, as JSON text plus a picture. Read-only, returns at once.

        Main fields of the JSON:
        - state: "no_scan_yet", "scanning", "holding" (waiting for your decision), "restarting" (a tip exchange is
          under way, a new scan follows) or "finished" (session over).
        - scan (0 = first; each tip exchange starts the next), lines_done, lines_total.
        - hold (only while holding): reasons, seconds_left, and what happens then without a decision.
        - hold_planned (only after a tip event, before its hold): the scan goes on at least until before_line to measure
          the changed tip, then holds for your decision. Note your first suggestion (act, kind suggest), then wait.
        - goal: the operator's text and min_quality (0 to 1).
        - rescan (only after act rescan): early lines compared with their first scan; verdict and text.
        - tip: latest estimate of the tip: radius in nm, extra_contacts (a second apex or debris; each draws a ghost
          image of every feature at its offset in nm), and against_nominal, the change against the tip as delivered.
          radius_nm null = the tip has just changed and needs about 64 more lines before its shape is known. A
          confidence of 0.1 or less means the radius is a guess.
        - quality: scores from 0 (useless) to 1 (as good as a fresh tip); alarm = below min_quality; null = not
          measured or withheld, never "good". tip = what the tip costs, general = the error within the lines. If
          there is a field combined (the worse of the two), that is the number compared with min_quality; limited_by
          names the worse one ("tip": a fresh tip helps; "within": it does not, slower lines do), and state and
          tip_state say why a number is missing. If tip_state is "withheld" (after debris, or a double tip whose second
          apex was not measured), combined does not show tip damage: judge by the event and the picture. lag_grade low: scan slower
          or raise Ki; noise_grade low: average, or find the noise source.
        - sources: where tip, quality and speed come from. "oracle" means simulated truth, not a measurement.
        - events: all tip events, quality alarms and scan ends so far.
        - scan_info.seconds_since_last_record: if this grows far beyond one line time while the state is "scanning",
          the scan process has died; tell the operator.
        The picture (absent before the first scan) shows the height image, the feedback error, event probability and
        quality against the scan line, and the tip shape now and before the last event. Red lines mark tip events.
        """
        session.refresh()
        out: list = [json.dumps(session.status(), indent=1, allow_nan=False)]
        try:
            png = session.picture()
        except Exception as err:                          # the numbers matter more than the picture
            png = None
            out.append(f"no picture: {type(err).__name__}: {err}")
        if png is not None:
            out.append(Image(data=png, format="png"))
        return out

    @server.tool(structured_output=False)
    async def wait_for_event(
            timeout_s: Annotated[float, Field(description="longest wait in seconds, 0 to 300")] = 60.0) -> str:
        """Wait until something needs attention: the scan is ready to start and waits for its settings, a tip event, a quality
        alarm (quality fell below min_quality) or the end of a scan. Use this instead of calling get_status repeatedly.

        Returns JSON: events (everything not yet returned by an earlier call, so nothing that happened before this
        call or between two calls is lost; each entry has type "ready_to_start", "tip_event", "quality_alarm", "decision_needed" (the planned
        hold has begun) or "scan_end", the scan
        number and the line), timed_out (true = nothing happened within timeout_s seconds, simply call again), and
        the current state. If the state is "holding", the scan waits for act: exchange_tip, continue or stop. Events
        may be older than the current state: check state and hold before acting. Right after a tip event its effect
        on the quality may still be unknown (quality null in get_status); with continue the scan goes on, and a
        quality alarm follows if the goal is missed. A scan_end with reason
        "tip_exchange" is followed by a new scan; after any other reason the session is over.
        """
        if not math.isfinite(timeout_s) or not 0 <= timeout_s <= MAX_WAIT_S:
            raise ValueError(f"timeout_s must be a number from 0 to {MAX_WAIT_S:g} seconds, got {timeout_s}")
        end = time.monotonic() + timeout_s
        session.refresh()
        while (len(session.news) == session.delivered and session.state != "finished"
               and time.monotonic() < end):
            await anyio.sleep(min(_POLL_S, max(end - time.monotonic(), 0.0)))
            session.refresh()
        if len(session.news) > session.delivered and session.state == "scanning":
            # alarm and hold are written right after the event: let them arrive, so one answer tells it all
            await anyio.sleep(0.3)
            session.refresh()
        events = session.take_news()                      # no await after this line, or a cancel would lose them
        return json.dumps({"events": events, "timed_out": not events and session.state != "finished",
                           **session.summary()}, indent=1, allow_nan=False)

    async def command(kind: str, args: dict | None) -> str:
        ident = session.send(kind, args)
        end = time.monotonic() + (0 if session.state == "no_scan_yet" else _RESCAN_WAIT_S if kind == "rescan" else _EFFECT_WAIT_S)
        while (found := session.outcome(ident)) is None and time.monotonic() < end:
            await anyio.sleep(0.05)
        if found is not None and found["effect"] == "refused":
            raise ValueError(found["reason"])
        if kind in DECISIONS and found is not None:       # let the hold end, the scan end or the next scan start
            await anyio.sleep(0.2)
            session.refresh()
        if kind == "rescan" and found is not None:
            found["result"] = session.rescan
        found = found or {"effect": "queued, takes effect before the next line"}
        return json.dumps({"command": kind, **found, **session.summary()}, indent=1, allow_nan=False)

    @server.tool(structured_output=False)
    async def set_goal(
            text: Annotated[str, Field(description="the operator's goal in words, with everything that matters for decisions; about "
                                          "80 characters fit on the operator's screen")],
            min_quality: Annotated[float, Field(description="lowest acceptable quality, 0 to 1")]) -> str:
        """Set what this scan is for, and the quality below which the alarm is raised. May be called before the scan
        starts and at any time during it; the latest goal counts and carries over to the scan after a tip exchange.

        text is recorded for people and for you; only min_quality changes what the scan process does. Quality 1 = as
        good as a fresh tip. Guide: about 0.7 to 0.8 for a high-quality image or measured sizes, about 0.3 for a
        quick overview where ghosts and blunt edges are acceptable. During a hold the scan goes on holding: follow
        with act. If the quality is already below a raised min_quality, the alarm comes with the next line.
        """
        return await command("set_goal", {"text": text, "min_quality": min_quality})

    @server.tool(structured_output=False)
    async def tune_settings(
            target_nm: Annotated[float | None, Field(description="largest acceptable image error in nm rms, 0.03 to 1; leave out for "
                                                     "the error of the present settings")] = None) -> str:
        """Find the fastest scan settings whose image error stays at or below a target. Only before the scan starts (state
        "holding", reason "start"). Changes nothing by itself.

        It scans a test patch of the same kind of sample, not the area of the scan, about 30 times with a fresh tip and other
        settings (line rate, gains, setpoint) each time, judged by the error that feedback lag and noise leave in the image,
        estimated from the recorded lines. Takes about 5 s. The damage a worn tip does is not part of this error.

        Returns JSON: target_nm, met, present (settings, image_error_nm and whole_scan_s, the time of the whole scan, now) and, if
        met, found (the same for the best settings), times_faster and to_apply, the two calls of act that set them. If met is false no
        trial reached the target: ask for a larger one or keep the present settings. You choose the target from the
        operator's goal: a smaller error costs time, a larger one saves it. You may try two or three targets. The line rate is limited to
        11 per second, above which the tip tracker becomes unreliable. The settings hold for this simulated instrument.
        """
        session.refresh()
        if not session.ready_to_start:
            raise ValueError(f"settings are tuned before the first line only (state: {session.state}); during the scan use act set_speed or set_gains")
        from copilot.mcp.tuning import tune

        result = await anyio.to_thread.run_sync(tune, session.view.header, target_nm, session.folder)
        session.refresh()
        return json.dumps({**result, **session.summary()}, indent=1, allow_nan=False)

    @server.tool(structured_output=False)
    async def get_report_facts() -> str:
        """Facts for the report at the end of the session, as JSON, all taken from the scan logs. Read-only.

        Per scan: settings, scan time, events, your decisions, quality and the size of each error before and after the tip change,
        and line_ranges: which lines were recorded before the change, which are uncertain, which came after it. how_to_read says what
        the numbers mean. Scans are called "scan 1", "scan 2", ... here and on the operator's screen (the other tools count from 0).
        """
        session.refresh()
        if session.view is None or not session.view.lines_done:
            raise ValueError("nothing has been scanned yet")
        return json.dumps(report.facts(session.views, session.folder), indent=1, allow_nan=False)

    @server.tool(structured_output=False)
    async def save_report(
            text: Annotated[str, Field(description="the report, 80 to 1500 characters; short paragraphs, headings as '## Heading'")]) -> str:
        """Save your report for the operator, shown as the last page of the session. A second call replaces the first.

        Write for the person who set the goal, about 150 words: what they can now measure and on which scan and lines, what
        happened and what you decided, and what stays uncertain. Judge which lines serve the operator's measurement; say
        it if damaged lines are still good enough for it, or not. Use only numbers from get_report_facts.

        Returns JSON with numbers_not_in_the_facts: numbers of your text that the facts do not hold. If there are any, correct them and save again.
        """
        session.refresh()
        if session.state != "finished":
            raise ValueError(f"the session is not finished (state: {session.state})")
        return json.dumps(report.save(session.folder, text, report.facts(session.views, session.folder)), indent=1)

    @server.tool(structured_output=False)
    async def act(
            kind: Annotated[str, Field(description="one of: " + ", ".join(ACTIONS),
                                       json_schema_extra={"enum": list(ACTIONS)})],
            args: Annotated[dict[str, Any] | None, Field(description="arguments of suggest, rescan, set_speed or set_gains; leave "
                                                         "out for the other actions")] = None,
            reason: Annotated[str | None, Field(description="with suggest, exchange_tip, continue and stop: why, in one sentence of at most 240 "
                                                "characters; shown to the operator")] = None) -> str:
        """Act on the running scan. Takes effect before the next line; the answer says from which line.

        Decisions (they end a hold). Give the reason in terms of what the operator wants to measure. The quality number does not know the
        measurement: it counts any difference from a fresh tip, so judge from the picture and the tip what this damage does to it.
        - continue: keep scanning with the present tip, or start the scan when it is ready to start. Only while the scan is
          holding. The tip stays as it is, so the rest of the image has the quality shown now.
        - exchange_tip: end this scan, mount a fresh tip and scan the same area again from line 0 as a new scan. Costs
          the time of a whole scan and a tip; the lines so far stay in the old log. Cannot be undone.
        - stop: end the scan and the session. Cannot be undone.
        First suggestion (only while hold_planned is shown, right after a tip event):
        - suggest, args {"decision": "exchange_tip"} or {"decision": "continue"}: what you would do if you had to decide now, with the
          operator's goal in mind. Only noted and shown to the operator; the scan goes on and asks you again once the tip is measured.
        Evidence (only after a tip event, while the scan holds or hold_planned is shown; once per decision):
        - rescan, args {"n_lines": 48}: go back and scan early lines, from before the tip event, again with the tip of now, and compare.
          Says whether the objects came back as before, wider, doubled or changed otherwise. Costs the time of these lines; the image
          and the scan are not touched. 16 to 96 lines; refused if too few lines lie before the event.
        Settings (they do not end a hold, and stay in force after a tip exchange):
        - set_speed, args {"line_rate_hz": 2.0}: lines (trace plus retrace) per second, 0.1 to 20, less for very long
          lines. Slower lines follow steep edges better and take longer. Replaces automatic speed planning if any.
        - set_gains, args any of {"Ki": 4000, "Kp": 0.0, "setpoint_nm": 5.0}: Ki = integral gain in 1/s (100 to about
          10000; higher follows faster, too high rings), Kp = proportional gain without unit (0 to 0.2), setpoint_nm =
          cantilever deflection setpoint in nm (1 to 20; higher presses harder and wears tip and sample).
        """
        if kind not in ACTIONS:
            raise ValueError(f"unknown action {kind!r}; possible: {', '.join(ACTIONS)}")
        if reason is not None:
            args = {**(args or {}), "reason": reason}
        return await command(kind, args)

    return server


# ----------------------------------------------------------------------------------------------------------
# start
# ----------------------------------------------------------------------------------------------------------
class _ProtocolStdout:
    """Stands in for sys.stdout: `buffer` is the client's pipe (the mcp package writes there), any text printed
    by Python code goes to stderr."""

    def __init__(self, buffer):
        self.buffer = buffer

    def __getattr__(self, name):
        return getattr(sys.stderr, name)


def _guard_stdout() -> None:
    """Keep a private copy of the client's pipe and point file descriptor 1 at stderr, so that prints from
    Python, C libraries and child processes cannot break the protocol."""
    sys.stdout.flush()
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = _ProtocolStdout(pipe)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m copilot.mcp.server", description="MCP server (stdio) of the scan "
                                 "co-pilot. Reads the logs of a session folder and appends to its command file.")
    ap.add_argument("--session", default=os.environ.get(ENV_SESSION),
                    help=f"session folder of the scan process (default: environment variable {ENV_SESSION})")
    args = ap.parse_args(argv)
    if not args.session:
        ap.error(f"give --session FOLDER or set {ENV_SESSION}")
    _guard_stdout()
    print(f"scan-copilot MCP server, session {args.session}, pid {os.getpid()}", file=sys.stderr, flush=True)
    build_server(Session(args.session)).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
