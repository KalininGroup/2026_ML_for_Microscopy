"""Scan process of a co-pilot session: scans line by line, writes the log, obeys a command file. No language
model in here, and the scan never depends on one: every hold ends by itself.

    conda run --no-capture-output -n microhack python -m copilot.mcp.runner --session FOLDER      (repo root)

    run_session(folder, make_world, make_estimator, quality, planner=None, hold_s=60)             (as a library)

The parts that judge the scan come in two sets (`--brain`): "oracle" (here, reads the simulated truth) and "real"
(`copilot.mcp.real`: tracker, score, speed planner). The real set runs blind: `blind_header` and `blind_record` are
all it ever receives, no world object, no seed, no simulator diagnostics.

Session folder
- `scan_000.jsonl`, `scan_001.jsonl`, ...: one log per scan (`copilot.log`); a tip exchange starts the next one.
- `commands.jsonl`: one `contracts.Command` per line, appended by others, read once before every line and
  continuously during a hold. A command is logged with the line it takes effect before; a refused command is
  logged as a message of level "warning" that names the reason and the command's id.

Commands (`check_command` has the limits)
- set_goal {text, min_quality}: the quality alarm is raised while the quality is below min_quality (0 to 1).
- continue {}: end the hold, keep scanning with this tip.
- stop {}: end the scan (reason "stopped") and the session.
- exchange_tip {}: end the scan (reason "tip_exchange"), then scan the same sample again from line 0 with a
  fresh tip, in a new log. Goal, line rate and gains carry over.
- set_speed {line_rate_hz}: constant line rate from the next line on; switches a speed planner off for good.
- set_gains {Ki, Kp, setpoint_nm}: any subset, from the next line on.
- rescan {n_lines}: scan 16 to 96 early lines again with the tip of now and compare (`copilot.mcp.evidence`). Only after a tip
  event, during a hold or while one is planned, once per hold. The result is logged as a `Command` of kind "rescan_result",
  source "runner"; tracker, quality and image never see these lines.
Optional in the args of suggest, continue, stop and exchange_tip: `reason`, one sentence for the operator, logged and shown.
Optional in args: `id` (repeated in the log), `scan` and `hold` (the numbers the sender was looking at: a command
for an earlier scan or hold is refused, so a late "exchange_tip" cannot throw away the fresh tip).

Hold: after a tip event, or when the quality alarm goes from off to on, the runner stops before the next line.
continue, stop and exchange_tip end the hold; set_goal, set_speed and set_gains take effect and the hold goes on.
After `hold_s` seconds without a decision the default is applied: "continue" (or "stop" with
`default_action="stop"`). A tip is never exchanged by default.
With `decide_after=N` a tip event does not hold at once: the scan goes on, so that the new tip and its quality can be measured. It
holds at a quality alarm, or after N lines as soon as there is a quality number again, at the latest after 2 N lines. Until then the
log has a `Command` of kind "hold_planned" {before_line, at_latest, scan, reasons}; exchange_tip and stop work at any time.
- suggest {decision}: only while a hold is planned: what the sender would do if it had to decide now. Logged for the viewer, which
  marks it at the line of the alarm; it changes nothing in the scan.
With `wait_start=T` the first scan holds before line 0 (reason "start") for at most T seconds, so that the settings can be
chosen first; continue starts it, and so does the end of the time.
In the log a hold is a `Command` of kind "hold"
{hold, scan, reasons, hold_s, until_unix, default}, its end one of kind "hold_end" {hold, by}, both with source
"runner": contracts have no record type for it yet.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import html
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from copilot import contracts as c
from copilot.log import LogWriter
from copilot.viewer.scan_view import SECOND_TIP

__all__ = ["run_session", "check_command", "CommandFile", "OracleEstimator", "oracle_quality", "demo_scene",
           "blind_header", "blind_record", "COMMAND_FILE", "RUNNER", "DEFAULT_MIN_QUALITY"]

COMMAND_FILE = "commands.jsonl"
RUNNER = "runner"                       # source of the runner's own command records
DEFAULT_MIN_QUALITY = 0.7
DECISIONS = ("continue", "stop", "exchange_tip")
START = "start"                         # reason of the hold before the first line
MAX_REASON = 240                        # characters
RESCAN_LINES = 48
RESCAN_STEP_NM = 0.01                   # heights of the rescanned lines in the log: int16 in these steps, median of each line removed
RATE_HZ = (0.1, 20.0)
_DWELL_MIN_S = 25e-6                    # fastest pixel (the simulator's controller needs 20 us)
_STAMPS = ("id", "scan", "hold")


# ----------------------------------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------------------------------
def _number(args: dict, name: str, lo: float, hi: float, unit: str = "") -> float:
    v = args[name]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{name} must be a number from {lo:g} to {hi:g}{unit}, got {v!r}")
    return float(v)


def check_command(kind: str, args: dict | None, header: c.ScanHeader | None = None) -> dict:
    """The arguments of a command in clean form, or ValueError with a readable reason. Used by the server
    before it writes and by the runner before it obeys. `header` adds the limits of the scan at hand."""
    if args is not None and not isinstance(args, dict):
        raise ValueError(f"args must be an object, got {type(args).__name__}")
    args = dict(args or {})
    stamps = {k: args.pop(k) for k in _STAMPS if k in args}
    allowed = {"set_goal": {"text", "min_quality"}, "continue": set(), "stop": set(), "exchange_tip": set(),
               "suggest": {"decision"}, "rescan": {"n_lines"}, "set_speed": {"line_rate_hz"}, "set_gains": {"Ki", "Kp", "setpoint_nm"}}
    if kind not in allowed:
        raise ValueError(f"unknown command {kind!r}; known: {', '.join(allowed)}")
    why = args.pop("reason", None) if kind in (*DECISIONS, "suggest") else None
    if why is not None:
        if not isinstance(why, str) or not why.strip() or len(why) > MAX_REASON:
            raise ValueError(f"reason must be one sentence of at most {MAX_REASON} characters")
        stamps["reason"] = " ".join(html.unescape(why).split())      # some models write &lt; for <
    if kind == "rescan":
        args.setdefault("n_lines", RESCAN_LINES)
    extra = set(args) - allowed[kind]
    if extra:
        raise ValueError(f"{kind} does not take {', '.join(sorted(map(str, extra)))}; it takes "
                         f"{', '.join(sorted(allowed[kind])) or 'no arguments'}")
    missing = allowed[kind] - set(args) if kind != "set_gains" else set() if args else {"Ki, Kp or setpoint_nm"}
    if missing:
        raise ValueError(f"{kind} needs {', '.join(sorted(missing))}")
    if kind == "set_goal":
        text = args["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError("text must be a non-empty string of at most 500 characters")
        args = {"text": text.strip(), "min_quality": _number(args, "min_quality", 0.0, 1.0)}
    elif kind == "suggest":
        if args["decision"] not in DECISIONS:
            raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
    elif kind == "rescan":
        from copilot.mcp.evidence import N_LINES
        n = args["n_lines"]
        if isinstance(n, bool) or not isinstance(n, int) or not N_LINES[0] <= n <= N_LINES[1]:
            raise ValueError(f"n_lines must be a whole number from {N_LINES[0]} to {N_LINES[1]}, got {n!r}")
    elif kind == "set_speed":
        hi = RATE_HZ[1] if header is None else min(RATE_HZ[1], 0.5 / (header.n_px * _DWELL_MIN_S))
        args = {"line_rate_hz": _number(args, "line_rate_hz", RATE_HZ[0], hi, " Hz")}
    elif kind == "set_gains":
        loop = header.meta.get("loop", {}) if header is not None else {}
        # integral loop on a resonant piezo: stable below 2 zeta omega_0; stay under 80 % of it
        ki_max = 0.8 * 2 * (loop.get("zeta") or 0.1) * 2 * math.pi * (loop.get("f0_hz") or 10e3)
        limits = {"Ki": (100.0, math.floor(ki_max), " 1/s"), "Kp": (0.0, 0.2, ""), "setpoint_nm": (1.0, 20.0, " nm")}
        args = {k: _number(args, k, *limits[k]) for k in args}
    return {**args, **stamps}


class CommandFile:
    """Follows `commands.jsonl`. `poll()` returns (commands, problems); a broken line is a problem, not a crash."""

    def __init__(self, path):
        self.path, self._pos, self._tail = Path(path), 0, b""

    def poll(self) -> tuple[list, list]:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._pos)
                data = f.read()
        except OSError:                                   # not there yet, or briefly locked
            return [], []
        self._pos += len(data)
        *lines, self._tail = (self._tail + data).split(b"\n")
        commands, problems = [], []
        for raw in lines:
            if not raw.strip():
                continue
            try:
                cmd = c.loads(raw.decode("utf-8-sig"))
                if not isinstance(cmd, c.Command):
                    raise ValueError("not a command record")
                commands.append(cmd)
            except (ValueError, TypeError, AttributeError, KeyError) as err:
                problems.append(f"unreadable line in {COMMAND_FILE}: {err}")
        return commands, problems


# ----------------------------------------------------------------------------------------------------------
# what the real parts may see
# ----------------------------------------------------------------------------------------------------------
def blind_header(h: c.ScanHeader) -> c.ScanHeader:
    """What an operator knows before the scan: geometry, line rate, setpoint, the probe as delivered. Seeds, sample
    name, gains and noise parameters of the simulator are left out."""
    setpoint = h.meta.get("loop", {}).get("setpoint_nm")
    return c.ScanHeader(scan_id="scan", n_lines=h.n_lines, n_px=h.n_px, pixel_size_nm=h.pixel_size_nm,
                        line_rate_hz=h.line_rate_hz, source="blind", nominal_tip=h.nominal_tip,
                        meta={} if setpoint is None else {"loop": {"setpoint_nm": setpoint}})


def blind_record(rec: c.LineRecord) -> c.LineRecord:
    """The recorded channels in the precision of the log, the clock and the setpoint. So the log alone is enough to
    repeat everything the real parts did (`copilot.mcp.check_real` does that)."""
    rows = {name: None if getattr(rec, name) is None else getattr(rec, name).astype(np.float32).astype(np.float64)
            for name in ("height_trace", "height_retrace", "error_trace", "error_retrace")}
    return c.LineRecord(line=rec.line, pixel_size_nm=rec.pixel_size_nm, **rows, t_start_s=rec.t_start_s,
                        line_duration_s=rec.line_duration_s,
                        diag={k: rec.diag[k] for k in ("setpoint_nm",) if k in rec.diag})


# ----------------------------------------------------------------------------------------------------------
# stand-ins that read the truth ("--brain oracle")
# ----------------------------------------------------------------------------------------------------------
class OracleEstimator:
    """NOT an estimate: reads the true tip of every line and reports a change `delay` lines late."""
    name = "oracle (reads the true tip, no estimate)"

    def __init__(self, true_tips, delay: int = 3):
        self.truth, self.delay = list(true_tips), int(delay)

    def reset(self, header: c.ScanHeader) -> None:
        self.tip, self.segment, self.kind = header.nominal_tip, 0, "clean"

    def step(self, rec: c.LineRecord) -> c.TrackerRecord:
        k = rec.line
        new, events = self.truth[max(k - self.delay, 0)], ()
        if new != self.tip:
            self.kind = "double_tip" if any(lobe.kind == "apex" for lobe in new.lobes) else "abrupt_fracture"
            onset = next(i for i in range(max(k - self.delay, 0), k + 1) if self.truth[i] == new)
            events = (c.TipEvent(line=k, onset_line=onset, kind=self.kind, confidence=1.0, tip_before=self.tip,
                                 tip_after=new, source="oracle"),)
            self.tip, self.segment = new, self.segment + 1
        return c.TrackerRecord(line=k, p_event=1.0 if self.segment else 0.0,
                               class_probs=tuple(float(name == self.kind) for name in c.CLASSES), tip=self.tip,
                               tip_confidence=1.0, segment=self.segment, events=events)


def oracle_quality(rec: c.LineRecord, tracker: c.TrackerRecord, min_quality: float,
                   nominal: c.TipParams) -> c.QualityRecord:
    """Placeholder score: 1 for the nominal tip, less for a blunter tip or extra contacts near the apex. Made up
    for the demo, and as true as the tip it is given (an oracle's). `general` stays empty."""
    tip = tracker.tip or nominal
    score = math.sqrt(min(1.0, nominal.effective_radius_nm / tip.effective_radius_nm))
    for lobe in tip.lobes:
        score *= 1.0 - 0.6 * math.exp(-lobe.recess_nm / 3.0)
    return c.QualityRecord(line=rec.line, tip=round(score, 4), goal=min_quality, alarm=score < min_quality,
                           parts={"tip_radius_nm": tip.effective_radius_nm, "tip_contacts": 1 + len(tip.lobes)})


oracle_quality.name = "placeholder tip score on the oracle's tip"


# ----------------------------------------------------------------------------------------------------------
# the session
# ----------------------------------------------------------------------------------------------------------
class _Session:
    def __init__(self, folder: Path, make_world, make_estimator, quality, planner, hold_s, default_action,
                 speedup, say, blind, tip_maps=None, decide_after=0, wait_start=0.0):
        self.folder, self.make_world, self.make_estimator = folder, make_world, make_estimator
        self.quality, self.planner, self.hold_s, self.default = quality, planner, hold_s, default_action
        self.speedup, self.say, self.blind, self.tip_maps = speedup, say, blind, tip_maps
        self.decide_after, self.wait_start = decide_after, wait_start
        self.file = CommandFile(folder / COMMAND_FILE)
        self.goal = {"text": "", "min_quality": DEFAULT_MIN_QUALITY}
        self.rate = None                                  # operator's line rate; None: world or planner decides
        self.gains: dict = {}
        self.changed = False                              # operator settings not yet sent to the world
        self.queue: list = []
        self.holds = 0                                    # number of holds so far, over the whole session
        self.scan = 0
        self.planned = False
        self.world, self.records, self.changed_line = None, [], None      # for a rescan: this scan's lines, its first tip event
        self.rescanned = False                            # once per hold

    def _rescan(self, n_lines: int, hold: int | None) -> dict:
        from copilot.mcp.evidence import rescan

        if self.changed_line is None:
            raise ValueError("there was no tip event in this scan, so there is nothing to compare")
        if hold is None and not self.planned:
            raise ValueError("only while the scan holds after a tip event, or while that hold is planned")
        if self.rescanned:
            raise ValueError("already done for this decision")
        seen, world = [], self.world

        class Kept:                                       # keeps the rescanned heights for the viewer
            if hasattr(world, "rescan"):
                def rescan(self, first, last):
                    seen.extend(world.rescan(first, last))
                    return seen

        result = rescan(Kept(), self.records, self.changed_line, n_lines)
        self.rescanned = True
        z = np.array([rec.height_trace for rec in seen])
        z = np.clip(np.round((z - np.median(z, axis=1, keepdims=True)) / RESCAN_STEP_NM), -32767, 32767).astype("<i2")
        return {**result, "heights": {"step_nm": RESCAN_STEP_NM, "shape": list(z.shape), "data": base64.b64encode(z.tobytes()).decode()}}

    def obey(self, log: LogWriter, header, line: int, hold: int | None) -> str | None:
        """Read the command file, apply what is new; returns the first decision. Commands after a decision that
        ends the scan stay queued for the next one."""
        commands, problems = self.file.poll()
        for text in problems:
            log.write(c.Message(text, level="warning", line=line, source=RUNNER))
        self.queue += commands
        while self.queue:
            cmd = self.queue.pop(0)
            try:
                args = check_command(cmd.kind, cmd.args, header)
                if args.get("scan", self.scan) != self.scan:
                    raise ValueError(f"it was meant for scan {args['scan']}, this is scan {self.scan}")
                if cmd.kind == "suggest" and not self.planned:
                    raise ValueError("no decision is planned: act instead, or wait for the next event")
                if cmd.kind == "continue" and hold is None:
                    raise ValueError("the scan is not holding")
                if cmd.kind == "continue" and args.get("hold", hold) != hold:
                    raise ValueError(f"it was meant for hold {args['hold']}, this is hold {hold}")
                if cmd.kind == "exchange_tip" and line == 0:
                    raise ValueError("nothing has been scanned yet: the tip is as delivered")
                result = self._rescan(args["n_lines"], hold) if cmd.kind == "rescan" else None
            except ValueError as err:
                tag = cmd.args.get("id") if isinstance(cmd.args, dict) else None
                log.write(c.Message(f"command {cmd.kind} refused: {err}" + (f" [id {tag}]" if tag else ""),
                                    level="warning", line=line, source=RUNNER))
                continue
            log.write(dataclasses.replace(cmd, args=args, line=line))
            self.say(f"scan {self.scan} line {line}: {cmd.kind} {json.dumps(args)} from {cmd.source or 'unknown'}")
            if result is not None:
                log.write(c.Command("rescan_result", result, line=line, source=RUNNER))
                if self.speedup:                          # the instrument needs this time too
                    time.sleep(result["seconds"] / self.speedup)
            elif cmd.kind == "set_goal":
                self.goal = {k: args[k] for k in ("text", "min_quality")}
            elif cmd.kind == "set_speed":
                self.rate, self.changed = args["line_rate_hz"], True
            elif cmd.kind == "set_gains":
                self.gains.update({k: v for k, v in args.items() if k not in _STAMPS})
                self.changed = True
            elif cmd.kind in DECISIONS:
                return cmd.kind
        return None

    def hold(self, log: LogWriter, header, line: int, reasons: list[str], hold_s: float | None = None) -> str:
        """Wait before `line` for a decision or the end of the hold time (hold_s: default that of the session)."""
        hold_s = self.hold_s if hold_s is None else hold_s
        default = "continue" if reasons == [START] else self.default
        number, self.holds = self.holds, self.holds + 1
        start = time.monotonic()
        log.write(c.Command("hold", {"hold": number, "scan": self.scan, "reasons": reasons, "hold_s": hold_s,
                                     "until_unix": round(time.time() + hold_s, 3), "default": default},
                            line=line, source=RUNNER))
        log.write(c.Message(f"holding before line {line} ({', '.join(reasons)}): waiting up to {hold_s:g} s "
                            f"for a decision, then {default}", level="warning", line=line - 1 if line else None, source=RUNNER))
        self.say(f"scan {self.scan} line {line}: holding ({', '.join(reasons)}), up to {hold_s:g} s")
        while True:
            decision, by = self.obey(log, header, line, number), "command"
            if decision is None and time.monotonic() - start >= hold_s:
                decision, by = default, "timeout"
                log.write(c.Command(decision, {"hold": number, "reason": "hold time ran out"}, line=line,
                                    source=RUNNER))
                self.say(f"scan {self.scan} line {line}: hold time ran out, default {decision}")
            if decision is not None:
                log.write(c.Command("hold_end", {"hold": number, "by": by}, line=line, source=RUNNER))
                return decision
            time.sleep(0.05)

    def _action(self, line: int, last) -> c.Action | None:
        action = None
        if self.planner is not None and self.rate is None:
            action = self.planner.plan(line, last)
        if self.changed:                                  # operator's settings: once, they stay in force
            self.changed = False
            base = action or c.Action(line=line)
            action = dataclasses.replace(base, gains={**(base.gains or {}), **self.gains} or None,
                                         line_rate_hz=base.line_rate_hz if self.rate is None else self.rate)
        return action

    def run_scan(self) -> str:
        """One scan, one log. Returns the end reason."""
        world = self.make_world(self.scan)
        h = world.header
        self.world, self.records, self.changed_line, self.rescanned = world, [], None, False
        est = self.make_estimator(blind_header(h) if self.blind else world)
        speed = getattr(self.planner, "name", type(self.planner).__name__) if self.planner else "constant line rate"
        header = dataclasses.replace(h, meta={
            **h.meta, "estimator": getattr(est, "name", type(est).__name__),
            "quality": getattr(self.quality, "name", getattr(self.quality, "__name__", "?")),
            "speed": speed if self.rate is None else "constant line rate set by command",
            "truth_access": not self.blind,
            **({} if self.tip_maps is None else {"tip_picture": getattr(self.tip_maps, "name", "height map by our neural network")}),
            "session": {"scan": self.scan, "hold_s": self.hold_s, "default": self.default}})
        seen = blind_header(h) if self.blind else header
        parts = [p for p in (est, self.quality, self.planner, self.tip_maps) if p is not None]
        for part in parts:
            if hasattr(part, "reset"):
                part.reset(seen)
        self.changed = self.rate is not None or bool(self.gains)
        line, last, alarm = 0, None, False
        due, planned, self.planned = None, [], False      # a hold put off: before which line, and why
        reason = "complete"
        self.say(f"scan {self.scan} started: {header.n_lines} lines")
        with LogWriter(self.folder / f"scan_{self.scan:03d}.jsonl", header) as log:
            try:
                log.write(c.Command("set_goal", dict(self.goal), line=0, source=RUNNER))     # the goal in force
                first = self.hold(log, header, 0, [START], self.wait_start) if self.wait_start and not self.scan else None
                while line < header.n_lines:
                    decision = first if first == "stop" else self.obey(log, header, line, None)
                    if decision is None:
                        action = self._action(line, last)
                        rec = world.step(action)
                        if rec is None:
                            break
                        if self.speedup and rec.line_duration_s:
                            time.sleep(rec.line_duration_s / self.speedup)
                        seen = blind_record(rec) if self.blind else rec
                        self.records.append(seen)
                        tr = est.step(seen)
                        if tr.events and self.changed_line is None:
                            self.changed_line = tr.events[0].line
                            if hasattr(self.tip_maps, "alarm"):
                                self.tip_maps.alarm(rec.line)
                        q = self.quality(seen, tr, self.goal["min_quality"], header.nominal_tip)
                        if self.rate is None and hasattr(self.planner, "observe"):
                            self.planner.observe(tr)
                        said = [m for p in (*parts, world) if hasattr(p, "pop_messages") for m in p.pop_messages()]
                        tip_map = self.tip_maps.step(seen) if self.tip_maps is not None else None
                        for r in (action, rec, tr, *tr.events, tip_map, q, *said):
                            if r is not None:
                                log.write(r)
                        reasons = [f"tip event: {e.kind}" for e in tr.events]
                        if q.alarm and not alarm:
                            reasons.append("quality alarm")
                        last, alarm, line = seen, q.alarm, line + 1
                        if self.decide_after and tr.events and "quality alarm" not in reasons:
                            planned, reasons = planned + reasons, []
                            if due is None:
                                # the second-tip check dates the change back: the lines since then count
                                since = min(e.onset_line if e.source == SECOND_TIP else e.line for e in tr.events)
                                due, latest, self.planned = max(since + self.decide_after, line), since + 2 * self.decide_after, True
                                log.write(c.Command("hold_planned", {"before_line": due, "at_latest": max(due, latest), "scan": self.scan, "reasons": planned},
                                                    line=line, source=RUNNER))
                                self.say(f"scan {self.scan} line {line}: {planned[0]}, decision wanted from line {due} on")
                        measured = (q.parts["combined"] if "combined" in q.parts else q.tip) is not None
                        if due is not None and (reasons or line >= due and (measured or line >= latest)):
                            reasons, planned, due, self.planned = planned + reasons, [], None, False
                        if reasons and line < header.n_lines:
                            if hasattr(world, "pause"):
                                world.pause()
                            decision = self.hold(log, header, line, reasons)
                            self.rescanned = False
                            if hasattr(world, "resume"):
                                world.resume()
                    if decision in ("stop", "exchange_tip"):
                        reason = "stopped" if decision == "stop" else "tip_exchange"
                        break
                log.end(c.ScanEnd(line, reason))
            except BaseException as err:                  # leave a finished log behind, then report the error
                why = "interrupted" if isinstance(err, KeyboardInterrupt) else "error"
                log.write(c.Message(f"scan process failed: {type(err).__name__}: {err}", level="warning", line=line,
                                    source=RUNNER))
                log.end(c.ScanEnd(line, why))
                raise
            finally:
                if hasattr(world, "close"):
                    world.close()
        self.say(f"scan {self.scan} ended after {line} lines: {reason}")
        return reason


def run_session(folder, make_world: Callable[[int], c.World], make_estimator: Callable[..., c.Estimator],
                quality: Callable = oracle_quality, planner=None, *, hold_s: float = 60.0,
                default_action: str = "continue", speedup: float | None = 1.0, goal: dict | None = None,
                say: Callable[[str], None] = lambda text: None, blind: bool = False, tip_maps=None,
                decide_after: int = 0, wait_start: float = 0.0) -> list[str]:
    """Run scans until one ends with anything but a tip exchange. Returns the end reasons.

    make_world(i): the i-th scan of the same sample (0 = the tip as it is, 1, 2, ... = a fresh tip). A world that drives an
        instrument may have pause() and resume() (around every hold), close() (when its scan ends for any reason) and pop_messages().
    make_estimator(world): a tip tracker. quality(rec, tracker, min_quality, nominal_tip) -> QualityRecord.
    planner: optional, `plan(line, last_record) -> Action` as in `copilot.control.speed`; `reset(header)` is
        called before each scan where it exists, also on `quality`; `observe(tracker_record)` after each line and
        `pop_messages()` (logged) where they exist.
    blind: estimator, quality and planner get `blind_header` and `blind_record` only; make_estimator is then called
        with the blind header instead of the world.
    tip_maps: optional, `reset(header)`, `step(record) -> TipMap or None` and, if it wants it, `alarm(line)` (`copilot.mcp.live_tip`); its maps go into the
        log for the viewer and decide nothing.
    decide_after: (at least) lines to go on after a tip event before the hold (0: hold at once), see the module text.
    wait_start: the first scan holds before line 0 for up to this many seconds, for the choice of the settings (0: no hold).
    speedup: a line takes its instrument time divided by this; None: as fast as possible.
    goal: {"text", "min_quality"} in force from the start. say: progress lines for a person.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob("scan_*.jsonl")):
        raise FileExistsError(f"{folder} already holds scan logs: use a new session folder")
    if default_action not in ("continue", "stop"):
        raise ValueError('default_action must be "continue" or "stop"')
    if not (hold_s >= 0 and math.isfinite(hold_s)) or (speedup is not None and not speedup > 0):
        raise ValueError("hold_s must be finite and >= 0, speedup positive or None")
    s = _Session(folder, make_world, make_estimator, quality, planner, float(hold_s), default_action, speedup, say,
                 blind, tip_maps, int(decide_after), float(wait_start))
    if goal is not None:
        s.goal = check_command("set_goal", goal)
    reasons = []
    while not reasons or reasons[-1] == "tip_exchange":
        reasons.append(s.run_scan())
        s.scan += 1
    return reasons


# ----------------------------------------------------------------------------------------------------------
# the simulated demo scan
# ----------------------------------------------------------------------------------------------------------
def demo_scene(*, n_lines: int = 192, n_px: int = 192, pixel_size_nm: float = 2.0, line_rate_hz: float = 2.0,
               change_line: int | None = None, seed: int = 0):
    """(make_world, make_estimator) of the demo: the viewer's demo surface; in scan 0 the tip becomes a double
    tip at `change_line` (default 45 % of the scan), every later scan has a fresh nominal tip throughout."""
    from copilot.samples.scan import sample_world        # numba: only where a scan is simulated
    from copilot.viewer.demo_log import DOUBLE_TIP, demo_surface

    change = int(round(0.45 * n_lines)) if change_line is None else int(change_line)
    if not 0 < change < n_lines:
        raise ValueError("change_line must lie inside the scan")
    surface, kind = demo_surface(n_lines, n_px, pixel_size_nm, seed)

    def make_world(i: int):
        tips = [c.NOMINAL_TIP] * n_lines if i else [c.NOMINAL_TIP] * change + [DOUBLE_TIP] * (n_lines - change)
        return sample_world(surface, tips, pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz,
                            scan_seed=seed + i, scan_id=f"demo-{seed}-scan-{i}", meta={"sample": kind})

    return make_world, lambda world: OracleEstimator(world.truth["tips"])


SCAN_DEFAULTS = {"oracle": {"lines": 192, "pixels": 192, "line_rate": 2.0, "seed": 0, "change_line": None},
                 "real": {"lines": 512, "pixels": 512, "line_rate": 3.0, "seed": 0, "change_line": 200}}


def add_scan_options(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--brain", choices=("oracle", "real"), default="oracle",
                    help="oracle: tip, event and quality read the simulated truth; real: tracker, score, speed planner")
    ap.add_argument("--lines", type=int, help="lines per scan (default 192, real 512)")
    ap.add_argument("--pixels", type=int, help="pixels per line (default 192, real 512)")
    ap.add_argument("--line-rate", type=float, help="line rate in Hz (default 2; real 3)")
    ap.add_argument("--change-line", type=int, help="line at which the tip changes (default 45 %% of the scan, real 200)")
    ap.add_argument("--speedup", type=float, default=1.0, help="times faster than the instrument (default 1)")
    ap.add_argument("--hold", type=float, default=120.0, help="longest wait for a decision in s (default 120)")
    ap.add_argument("--default-action", choices=("continue", "stop"), default="continue",
                    help="what happens when the hold time runs out (default continue)")
    ap.add_argument("--tip-after", choices=("blunt", "double", "lopsided"), default="blunt",
                    help="real: what the tip becomes at the change: blunt (15 nm), with a second apex drawn from the seed, or worn heavily on one side")
    ap.add_argument("--tip-device", choices=("auto", "cuda", "cpu"), default="auto", help="real: where the network for the tip picture runs; "
                    "auto: on the GPU if there is one, then a new picture every line instead of every 16")
    ap.add_argument("--tip-shape", choices=("classic", "free"), default="classic", help="real: the tip picture. classic: network, then blind reconstruction; "
                    "free: track T's network for free shapes alone")
    ap.add_argument("--tip-checkpoint", help="real, with --tip-shape free: weights file (default: the one in the repo)")
    ap.add_argument("--tip-model", help="real: model file of the tip alarm, e.g. model_v1.npz (default: the one in use)")
    ap.add_argument("--decide-after", type=int, default=0, help="lines to go on after a tip change before the scan holds "
                    "for a decision, to measure the new tip first; up to twice as many if there is no quality number yet "
                    "(default 0: hold at once; the quality needs 64)")
    ap.add_argument("--wait-start", type=float, default=0.0, help="hold before the first line for up to this many seconds, so that "
                    "the settings can be tuned first (default 0: start at once)")
    ap.add_argument("--seed", type=int, help="sample and noise (default 0)")


def fill_scan_options(args) -> None:
    """Defaults that depend on `--brain`."""
    for name, value in SCAN_DEFAULTS[args.brain].items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def run_demo_scan(args, session, *, goal: dict | None = None) -> list[str]:
    fill_scan_options(args)
    options = dict(hold_s=args.hold, default_action=args.default_action, speedup=args.speedup, goal=goal,
                   decide_after=args.decide_after, wait_start=args.wait_start,
                   say=lambda text: print(text, flush=True))
    if args.brain == "real":
        from copilot.mcp.live_tip import FreeShape, LiveShape, lopsided_tip
        from copilot.mcp.real import double_tip, real_parts, real_scene

        make_world = real_scene(n_lines=args.lines, n_px=args.pixels, line_rate_hz=args.line_rate,
                                change_line=args.change_line, seed=args.seed,
                                tip_after={"double": double_tip(args.seed), "lopsided": lopsided_tip()}.get(args.tip_after))

        def with_truth_file(i: int):                      # for the viewer only; nothing in the scan process reads it
            from copilot.viewer.tip_compare import write_truth
            write_truth(Path(session) / f"truth_{i:03d}.json", *make_world.truth(i))
            return make_world(i)

        device = None if args.tip_device == "auto" else args.tip_device
        shape = FreeShape(device, args.tip_checkpoint) if args.tip_shape == "free" else LiveShape(device)
        return run_session(session, with_truth_file, *real_parts(args.tip_model), blind=True, tip_maps=shape, **options)
    scene = demo_scene(n_lines=args.lines, n_px=args.pixels, line_rate_hz=args.line_rate,
                       change_line=args.change_line, seed=args.seed)
    return run_session(session, *scene, **options)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m copilot.mcp.runner", description="Simulated scan with a tip "
                                 "event; writes logs to a session folder and obeys its command file.")
    ap.add_argument("--session", required=True, help="session folder (new or without scan logs)")
    add_scan_options(ap)
    args = ap.parse_args(argv)
    try:
        run_demo_scan(args, args.session)
    except (ValueError, FileExistsError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
