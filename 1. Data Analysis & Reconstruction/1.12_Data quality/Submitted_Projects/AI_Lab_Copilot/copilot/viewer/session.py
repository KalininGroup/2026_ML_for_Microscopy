"""A whole session (folder with scan_000.jsonl, scan_001.jsonl, ...) without any drawing: state, story, playback.

    session = Session.load(folder)                       # finished session
    session = Session(); session.follow(folder)          # running one: call again for new records
    story(session, words)                                # goal, what was noticed, decision, result
    play = Playback(folder, speedup=8)                   # instrument clock -> video frames
    for moment in play.moments(fps=30): draw(play.session, moment)

The playback hands the records to the `ScanView`s in the order of the log, so a frame knows exactly what a
follower knew at that moment. Every text in `story` comes from a log record; the agent's own words are added
only from a transcript that is passed explicitly (`read_agent_words`) and stay separate from the log's text.

Holds: the log tells when a hold began and that it ended, not when. The playback therefore shows a fixed time.
"""
from __future__ import annotations

import datetime
import json
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from copilot.contracts import Action, Command, LineRecord, Message, TipEvent, TipParams
from copilot.log import LogFollower, read_log
from copilot.viewer.scan_view import SECOND_TIP, ScanView, second_tip_event

__all__ = ["Session", "Playback", "Moment", "AgentWords", "read_agent_words", "holds", "story", "scan_state",
           "start_choice", "tip_now", "quality_now", "quality_value", "goal_now", "truth_known", "is_simulated", "DECISIONS"]

DECISIONS = {"exchange_tip": "Exchange the tip, scan again", "continue": "Continue with this tip", "stop": "Stop the scan"}


# ----------------------------------------------------------------------------------------------------------
# state of a session
# ----------------------------------------------------------------------------------------------------------
def _scan_files(folder) -> list[Path]:
    return sorted(Path(folder).glob("scan_*.jsonl"))


class Session:
    """`views`: one ScanView per scan that has at least its header, in order."""

    def __init__(self):
        self.views: list[ScanView] = []
        self._followers: dict[Path, tuple[LogFollower, ScanView]] = {}

    @classmethod
    def load(cls, folder) -> "Session":
        out = cls()
        out.follow(folder)
        return out

    def follow(self, folder) -> int:
        """Apply what was written since the last call; returns the number of new records. The folder may not
        exist yet."""
        n = 0
        for path in _scan_files(folder):
            if path not in self._followers:
                self._followers[path] = (LogFollower(path), ScanView())
            follower, view = self._followers[path]
            n += view.update(follower.poll())
        self.views = [v for _, (_, v) in sorted(self._followers.items()) if v.header is not None]
        return n


def truth_known(view: ScanView) -> bool:
    """The values shown were read from the simulated truth (oracle), not estimated."""
    meta = view.header.meta
    return bool(meta.get("truth_access")) or any("oracle" in str(meta.get(k, "")) for k in ("estimator", "demo"))


def is_simulated(view: ScanView) -> bool:
    return view.header.source in ("afm_sim", "auburn_official")


def holds(view: ScanView) -> list[dict]:
    """Holds and decisions of one scan, in order: {"hold": Command or None, "decision": Command or None,
    "ended": bool}. A stop or tip exchange without a hold has "hold" None."""
    out: list[dict] = []
    for r in view.commands:
        is_open = bool(out) and not out[-1]["ended"]
        if r.kind == "hold":
            out.append({"hold": r, "decision": None, "ended": False})
        elif r.kind == "hold_end" and is_open:
            out[-1]["ended"] = True
        elif r.kind in DECISIONS:
            if is_open:
                out[-1]["decision"] = r
            else:
                out.append({"hold": None, "decision": r, "ended": True})
    return out


def _before_start(hold: dict) -> bool:
    """The hold before the first line, for the settings: not a decision about the tip."""
    return hold["hold"] is not None and hold["hold"].args.get("reasons") == ["start"]


def start_choice(view: ScanView) -> tuple[dict, str]:
    """Settings that were chosen while the scan waited for its start, and the reason given with "continue"."""
    end = next((i for i, r in enumerate(view.commands) if r.kind == "hold_end" and r.line == 0), None)
    chosen, reason = {}, ""
    for r in view.commands[:end] if end is not None else []:
        if r.kind in ("set_speed", "set_gains"):
            chosen.update({k: v for k, v in r.args.items() if k in ("line_rate_hz", "Ki", "Kp", "setpoint_nm")})
        elif r.kind == "continue" and r.source == "agent":
            reason = r.args.get("reason", "")
    return chosen, reason


def scan_state(view: ScanView) -> str:
    """"paused", "finished" or "scanning"."""
    if view.end is not None:
        return "finished"
    h = holds(view)
    return "paused" if h and not h[-1]["ended"] else "scanning"


def _last_tracked(view: ScanView) -> int:
    known = np.flatnonzero(np.isfinite(view.p_event))
    return int(known[-1]) if known.size else -1


def tip_now(view: ScanView) -> tuple[TipParams | None, float | None]:
    """Tip and confidence of the tracker's latest record, (None, None) when that record holds no tip. Never an
    earlier value."""
    k = _last_tracked(view)
    if k < 0 or view.tips[k] is None:
        return None, None
    conf = float(view.tip_confidence[k])
    return view.tips[k], conf if math.isfinite(conf) else None


def tip_shown(view: ScanView) -> tuple:
    """(tip or None, label) for the live tip picture: the newest height map if the log has any, else the tracker's tip."""
    from copilot.viewer.tip_compare import estimate_at

    if second_tip_event(view) is not None:
        return tip_now(view)[0], "two tips, from the doubled objects"
    if view.tip_maps:
        m = estimate_at(view, view.lines_done)
        few = any(m.first_line < e.line <= m.line for e in view.events)
        if m.source == "blind reconstruction":
            return m, "by reconstruction"
        return m, "from the network" + (", few lines since the change" if few else "")
    if not view.lines_done:
        return view.header.nominal_tip, "as delivered, not measured yet"
    tip, conf = tip_now(view)
    if tip is None:
        return None, ""
    return tip, "true tip, demo value" if truth_known(view) else "as delivered, not measured yet" if conf is None else (
        "as delivered, no change found" if tip == view.header.nominal_tip else "from the tracker")


def suggestion(view: ScanView, event: TipEvent) -> str | None:
    """What the agent said at this tip event it would do ("exchange_tip", ...), None if it has not been asked or has not answered."""
    plan = next((r for r in view.commands if r.kind == "hold_planned" and r.line == event.line + 1), None)
    later = [] if plan is None else view.commands[view.commands.index(plan):]
    return next((r.args["decision"] for r in later if r.kind == "suggest"), None)


def second_tip_words(tip) -> str:
    """All that is claimed about the second apex: where its image lies and how much lower it is."""
    b = tip.lobes[0]
    return f"copy shifted by {math.hypot(b.du_nm, b.dv_nm):.0f} nm, {b.recess_nm:.1f} nm lower"


def tip_width(tip_map, height_nm: float = 5.0) -> tuple[float, float]:
    """(longest, shortest) width of a tip map `height_nm` above its lowest point, nm."""
    y, x = np.nonzero(tip_map.kernel >= -min(height_nm, tip_map.valid_depth_nm))
    widths = [np.ptp(x * math.cos(a) + y * math.sin(a)) + 1 for a in np.linspace(0, math.pi, 36, endpoint=False)]
    return max(widths) * tip_map.pixel_size_nm, min(widths) * tip_map.pixel_size_nm


def tip_radius(tip) -> float | None:
    """Radius of a TipParams or a TipMap, nm."""
    return tip.radius_nm if hasattr(tip, "kernel") else tip.effective_radius_nm


def quality_value(q) -> float | None:
    """The number that is compared with the goal: `parts["combined"]` where the score has one, else the
    worse of the parts given."""
    if "combined" in q.parts:
        return q.parts["combined"]
    return min((v for v in (q.general, q.tip) if v is not None), default=None)


def quality_now(view: ScanView):
    """Latest quality record, None if it is older than the last tip event."""
    q = view.quality[-1] if view.quality else None
    if q is not None and view.events and q.line < view.events[-1].line:
        return None
    return q


def error_budget(view) -> dict | None:
    """{"tip", "lag", "noise"}: nm rms, estimates on the lines since the last tip event, None for one that is not known; tip "no change" while
    the tip counts as delivered (its error would be 0 by definition); None
    without a score. Three sizes, not shares: they do not add up."""
    q = quality_now(view)
    if q is None or q.parts.get("state") != "scored" or "line_noise_nm" not in q.parts:
        return None
    return {"tip": q.parts.get("tip_error_nm") if view.events else "no change", "lag": q.parts.get("tracking_nm"), "noise": q.parts["line_noise_nm"]}


def goal_now(session: Session) -> Command | None:
    """The goal in force. The runner repeats it at the start of a scan; the record of who set it is kept."""
    goal = None
    for v in session.views:
        for r in v.commands:
            if r.kind == "set_goal":
                same = goal is not None and all(r.args.get(k) == goal.args.get(k) for k in ("text", "min_quality"))
                goal = goal if same else r
    return goal


# ----------------------------------------------------------------------------------------------------------
# the agent's own words
# ----------------------------------------------------------------------------------------------------------
@dataclass
class AgentWords:
    """From a Claude Code transcript (stream-json): per decision (kind, time of the call, text the agent wrote
    next), and the first paragraph of its last text."""
    decisions: list[tuple[str, float | None, str]] = field(default_factory=list)
    closing: str = ""


def _unix(stamp) -> float | None:
    try:
        return datetime.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read_agent_words(path) -> AgentWords:
    """Reads UTF-8 or UTF-16. Used is only text the agent addressed to the user: text blocks, and progress notes
    that the transcript marks as narration. Nothing is rephrased."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    words = AgentWords()
    waiting = False                                       # the last decision still has no text
    for line in text.splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if not isinstance(o, dict) or o.get("type") != "assistant":
            continue
        content = (o.get("message") or {}).get("content")
        for i, block in enumerate(content if isinstance(content, list) else []):
            said = ""
            if block.get("type") == "text":
                said = block.get("text") or ""
                words.closing = said.strip().split("\n\n")[0].strip()
            elif block.get("type") == "thinking" and i in (o.get("narration_block_indexes") or []):
                said = block.get("thinking") or ""
            elif block.get("type") == "tool_use" and str(block.get("name", "")).endswith("__act"):
                kind = (block.get("input") or {}).get("kind")
                if kind in DECISIONS:
                    words.decisions.append((kind, _unix(o.get("timestamp")), ""))
                    waiting = True
            if said.strip() and waiting:
                kind, when, _ = words.decisions[-1]
                words.decisions[-1] = (kind, when, " ".join(said.split()))
                waiting = False
    return words


# ----------------------------------------------------------------------------------------------------------
# the story in four rows
# ----------------------------------------------------------------------------------------------------------
def _plain(kind: str) -> str:
    return kind.replace("_", " ")


def _who(source: str) -> str:
    return {"agent": "AI agent", "rule": "Fixed rule", "runner": "Default, nobody answered"}.get(source, source or "Unknown")


def story(session: Session, words: AgentWords | None = None) -> list[dict]:
    """Rows "goal", "noticed", "decision", "result": {"row", "scan", "line", "main", "detail", "quote",
    "alert"}. "main" is "" while there is nothing to tell. "quote" holds the agent's words, verbatim."""
    rows = {name: {"row": name, "scan": None, "line": None, "main": "", "detail": "", "quote": "", "alert": False}
            for name in ("goal", "noticed", "decision", "result")}
    if not session.views:
        return list(rows.values())
    goal = goal_now(session)
    if goal is not None and goal.args.get("text"):
        rows["goal"].update(main=goal.args["text"], line=goal.line, detail=f"Minimum quality {goal.args['min_quality']:.2f}, "
                            f"set by: {_who(goal.source)}")
    elif goal is not None:
        rows["goal"].update(detail=f"No goal entered yet. Minimum quality {goal.args['min_quality']:.2f} by default")

    n_agent = 0                                           # agent decisions so far, to find its words
    for i, v in enumerate(session.views):
        known = truth_known(v)
        for ev in v.events:
            sure = "" if ev.confidence is None or known else f", confidence {ev.confidence:.2f}"
            rows["noticed"].update(scan=i, line=ev.line, main="Tip change detected", alert=True,
                                   detail=(f"{'Type' if known else 'Estimated type'}: {_plain(ev.kind)}{sure}" if ev.kind != "unknown"
                                           else sure.removeprefix(", ").capitalize()))
            if ev.source == SECOND_TIP:
                rows["noticed"].update(main="Second tip found", detail=f"{second_tip_words(ev.tip_after).capitalize()}, from about line {ev.onset_line} on")
            rows["decision"].update(scan=None, line=None, main="", detail="", quote="")
        for r in v.commands:                              # replaced below as soon as its hold has begun
            if r.kind == "hold_planned":
                rows["decision"].update(detail="Measuring the new tip first")
            elif r.kind == "suggest" and r.args.get("reason") and rows["decision"]["detail"]:
                rows["decision"].update(quote=r.args["reason"])
            elif r.kind == "rescan_result":
                rows["noticed"].update(detail="Early lines scanned again: " + {"doubled": "objects now doubled", "wider": "objects now wider", "as before": "objects as before",
                                                                                               "unclear": "nothing to judge by"}.get(r.args["verdict"], "objects changed"))
        for h in holds(v):
            hold, decision = h["hold"], h["decision"]
            if _before_start(h):
                n_agent += decision is not None and decision.source == "agent"
                if not h["ended"]:
                    rows["decision"].update(detail="Choosing the settings first")
                continue
            if hold is not None:
                if "quality alarm" in hold.args.get("reasons", []):
                    q = next((q for q in v.quality if q.line == hold.line - 1), None)
                    low = None if q is None else quality_value(q)
                    number = "" if low is None or q.goal is None else f"Quality {low:.2f} is below the minimum {q.goal:.2f}"
                    if any(ev.line == hold.line - 1 or ev.source == SECOND_TIP and ev.line < hold.line for ev in v.events):
                        rows["noticed"]["detail"] += f". {number}" if number and v.events[-1].source != SECOND_TIP else ""
                    else:
                        rows["noticed"].update(scan=i, line=hold.line - 1, main="Quality alarm", alert=True, detail=number)
                rows["decision"].update(scan=i, line=hold.line, main="", quote="", detail="Scan paused, waiting for a decision")
            if decision is None:
                continue
            detail, quote = _who(decision.source), ""
            if decision.source == "agent":
                if words is not None and n_agent < len(words.decisions) and words.decisions[n_agent][0] == decision.kind:
                    _, when, quote = words.decisions[n_agent]
                    began = None if hold is None else hold.args.get("until_unix", math.nan) - hold.args.get("hold_s", math.nan)
                    if when is not None and began is not None and 0 <= when - began < 3600:
                        detail += f", answered after {when - began:.0f} s"
                n_agent += 1
                quote = decision.args.get("reason") or quote
            rows["decision"].update(scan=i, line=decision.line, main=DECISIONS[decision.kind], detail=detail, quote=quote)
    last = session.views[-1]
    if last.end is not None and last.end.reason != "tip_exchange":
        q = quality_now(last)
        value = None if q is None else quality_value(q)
        whole = last.lines_done == last.header.n_lines
        rows["result"].update(scan=len(session.views) - 1, line=last.lines_done - 1,
                              main="Scan complete" if whole else f"Scan ended: {_plain(last.end.reason)}",
                              detail="No quality number" if value is None or q.goal is None else
                              f"Quality {value:.2f} ({'demo value' if truth_known(last) else 'estimate'}), minimum {q.goal:.2f}: goal " + ("missed" if value < q.goal else "met"),
                              quote="" if words is None else words.closing)
    return list(rows.values())


# ----------------------------------------------------------------------------------------------------------
# playback
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Moment:
    """One frame. phase: "scan", "paused" (hold, no decision yet), "decided" (hold, with the decision),
    "end" (last state) or "compare" (first against last scan). speed: instrument seconds per video second now
    (None while the clock stands still). phase_s: how long this phase is shown; for a hold, both of its phases."""
    t_video: float
    scan: int
    phase: str
    speed: float | None
    phase_s: float
    front: float | None = None                            # lines scanned including the part of the running one


class Playback:
    """Plays a finished (or abandoned) session.

    speedup: instrument seconds per video second. slow: factor by which the `slow_lines` lines up to a tip event
    run slower. paused_s, decided_s: how long a hold is shown before and with its decision. end_s: last frame.
    compare_s: comparison of the first and the last scan, if there is more than one.
    seconds: length of the whole video; `speedup` is then worked out from it (short videos: `SHORT` for the other times).
    """
    SHORT = {"slow": 1.0, "paused_s": 1.5, "evidence_s": 2.5, "decided_s": 6.0, "end_s": 0.5, "compare_s": 5.0, "start_s": 0.5, "truth_s": 6.0, "setup_s": 6.0, "report_s": 8.0}


    def __init__(self, folder, *, speedup: float = 8.0, slow: float = 4.0, slow_lines: int = 24, paused_s: float = 4.0,
                 decided_s: float = 8.0, end_s: float = 3.0, compare_s: float = 10.0, start_s: float = 1.0, truth_s: float = 8.0,
                 setup_s: float = 8.0, report_s: float = 10.0, evidence_s: float = 3.0,
                 seconds: float | None = None):
        if not (speedup > 0 and slow >= 1 and min(paused_s, decided_s, end_s, compare_s, start_s) >= 0):
            raise ValueError("speedup must be positive, slow at least 1, and no time negative")
        self.folder = Path(folder)
        self.records = [r for r in (read_log(p) for p in _scan_files(folder)) if r]
        if not self.records:
            raise ValueError(f"{folder}: no scan logs (scan_000.jsonl, ...) found")
        self.speedup, self.slow, self.slow_lines = float(speedup), float(slow), int(slow_lines)
        self.paused_s, self.decided_s, self.end_s = paused_s, decided_s, end_s
        self.evidence_s = evidence_s                      # of a hold in which early lines were scanned again: shown before the decision
        self.compare_s, self.start_s, self.truth_s = compare_s, start_s, truth_s
        self.setup_s, self.report_s = setup_s, report_s   # pages before and after the live picture, if their files exist
        self.folder = Path(folder)
        self.full = Session()                             # the finished session (for fixed colour limits)
        for recs in self.records:
            v = ScanView()
            v.update(recs)
            self.full.views.append(v)
        self.plans = [self._plan(recs) for recs in self.records]
        self.session = Session()
        if seconds is not None:
            fixed = start_s + end_s + (compare_s if len(self.plans) > 1 else 0.0) + (truth_s if (self.folder / "truth_000.json").exists() else 0.0)
            fixed += sum(s for name, s in (("tuning.json", setup_s), ("report.md", report_s)) if (self.folder / name).exists())
            clock = 0.0                                   # instrument seconds, slow lines counted `slow` times
            for (ends, _, pauses), v in zip(self.plans, self.full.views):
                fixed += (paused_s + decided_s) * len(pauses) + evidence_s * sum(again is not None for _, _, again in pauses.values())
                events = [ev.line for ev in v.events]
                clock += sum((b - a) * (slow if any(k <= e + 1 and k > e - slow_lines for e in events) else 1.0)
                             for k, (a, b) in enumerate(zip([0.0, *ends], ends)))
            if seconds <= fixed + 1.0:
                raise ValueError(f"{seconds:g} s are too short: the pauses and last pages alone take {fixed:g} s")
            self.speedup = clock / (seconds - fixed)

    @staticmethod
    def _plan(recs) -> tuple[list[float], list[int], dict]:
        """(end time of each line, records known then, {lines done: (records when paused, when decided, when early lines had been scanned
        again or None)})"""
        header = recs[0]
        per_line = 1.0 / (header.line_rate_hz or 3.0)     # only where a line has no clock
        starts = []                                       # where the records of each line begin
        for i, r in enumerate(recs):
            if isinstance(r, LineRecord):
                starts.append(i - 1 if isinstance(recs[i - 1], Action) else i)
        ends, cuts, pauses, t = [], [], {}, 0.0
        for k, i in enumerate(starts):
            rec = next(r for r in recs[i:i + 2] if isinstance(r, LineRecord))
            begin = t if rec.t_start_s is None else max(rec.t_start_s, t)
            t = begin + (rec.line_duration_s or per_line)
            stop = starts[k + 1] if k + 1 < len(starts) else len(recs)
            hold = next((j for j in range(i, stop) if isinstance(recs[j], Command) and recs[j].kind == "hold"), None)
            if hold is not None:
                done = next((j for j in range(hold, stop) if isinstance(recs[j], Command) and recs[j].kind == "hold_end"),
                            stop - 1)
                said = hold + 1
                while said < done and isinstance(recs[said], Message):
                    said += 1
                again = next((j + 1 for j in range(said, done) if isinstance(recs[j], Command) and recs[j].kind == "rescan_result"), None)
                pauses[k + 1] = (said, done + 1, again)
            elif k + 1 == len(starts) and len(recs) > 1 and type(recs[-1]).__name__ == "ScanEnd":
                stop = len(recs) - 1
            ends.append(t)
            cuts.append(stop if hold is None else hold)
        return ends, cuts, pauses

    def _show(self, scan: int, n: int) -> None:
        """Bring `self.session` to the state after the first n records of `scan` (forward only)."""
        while len(self.session.views) <= scan:
            done = len(self.session.views) - 1
            if done >= 0:
                self._show(done, len(self.records[done]))
            self.session.views.append(ScanView())
            self._applied = 0
        self.session.views[scan].update(self.records[scan][self._applied:n])
        self._applied = max(self._applied, n)

    def moments(self, fps: float = 30.0):
        """Yields one `Moment` per frame; `self.session` is then in the state of that frame."""
        self.session, self._applied = Session(), 0
        frame = 0

        def still(scan, phase, seconds, whole=None):
            nonlocal frame
            for _ in range(int(round(seconds * fps))):
                yield Moment(frame / fps, scan, phase, None, whole or seconds)
                frame += 1

        for i, (ends, cuts, pauses) in enumerate(self.plans):
            self._show(i, 1 + next((k for k, r in enumerate(self.records[i][1:]) if isinstance(r, (Action, LineRecord))),
                                   len(self.records[i]) - 1))
            events = sorted(ev.line for ev in self.full.views[i].events)
            if i == 0:
                yield from still(i, "scan", self.start_s)
            t, shown = 0.0, 0
            while shown < len(ends):
                near = any(shown <= e + 1 and shown > e - self.slow_lines for e in events)
                speed = self.speedup / (self.slow if near else 1.0)
                t += speed / fps
                done = bisect_right(ends, t + 1e-9)
                hold = next((k for k in sorted(pauses) if shown < k <= done), None)
                if hold is not None:                      # stop exactly at the hold
                    done, t = hold, ends[hold - 1]
                if done > shown:
                    shown = done
                    self._show(i, cuts[done - 1])
                if hold is None:
                    begin = ends[shown - 1] if shown else 0.0
                    part = (t - begin) / max(ends[shown] - begin, 1e-9) if shown < len(ends) else 0.0
                    yield Moment(frame / fps, i, "scan", speed, 0.0, shown + min(max(part, 0.0), 1.0))
                    frame += 1
                else:
                    said, decided, again = pauses[hold]
                    whole = self.paused_s + self.decided_s + (self.evidence_s if again is not None else 0.0)
                    self._show(i, said)
                    yield from still(i, "paused", self.paused_s, whole)
                    if again is not None:
                        self._show(i, again)
                        yield from still(i, "paused", self.evidence_s, whole)
                    self._show(i, decided)
                    yield from still(i, "decided", self.decided_s, whole)
            self._show(i, len(self.records[i]))
        last = len(self.records) - 1
        yield from still(last, "end", self.end_s)
        if last:
            yield from still(last, "compare", self.compare_s)
