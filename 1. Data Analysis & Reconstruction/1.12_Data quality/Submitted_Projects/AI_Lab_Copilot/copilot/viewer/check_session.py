"""Self-check of the session view (part of `python -m copilot.viewer --selfcheck`). Makes its own small sessions with
the scan runner; needs no files from outside, no window and no ffmpeg (the MP4 part is skipped without it).
"""
from __future__ import annotations

import datetime
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.viewer.session import (DECISIONS, Playback, Session, holds, quality_now, quality_value, read_agent_words,
                                    story, tip_now)
from copilot.viewer.session_figure import H, W, SessionFigure, height_limits
from copilot.viewer.session_play import count_frames, export, find_ffmpeg, follow_session, stills

__all__ = ["check_session"]

_N, _CHANGE, _GAP = 72, 30, 16
_GOAL = {"text": "Self-check goal: measure the size of the features", "min_quality": 0.6}
_SAID = "The tip changed, so I exchange it – sizes matter here."


class _Scripted:
    """Stands in for a tracker: reports the change 3 lines late and has no tip for `_GAP` lines after it."""
    name = "scripted tracker of the self-check"

    def __init__(self, tips):
        self.tips = tips

    def reset(self, header):
        self.event = None

    def step(self, rec):
        k, events = rec.line, ()
        if self.event is None and k >= 3 and self.tips[k - 3] != c.NOMINAL_TIP:
            self.event = k
            events = (c.TipEvent(line=k, kind="abrupt_fracture", confidence=0.8, tip_before=c.NOMINAL_TIP, source="scripted"),)
        gap = self.event is not None and k < self.event + _GAP
        return c.TrackerRecord(line=k, p_event=0.0 if self.event is None else 0.8,
                               tip=None if gap else c.NOMINAL_TIP if self.event is None else self.tips[k],
                               tip_confidence=None if gap or k < 8 else 0.5, segment=int(self.event is not None), events=events)


def _quality(rec, tracker, minimum, nominal):
    """No number without a tip, 0.9 on the nominal tip, 0.4 on any other."""
    value = None if tracker.tip is None else 0.9 if tracker.tip == nominal else 0.4
    return c.QualityRecord(line=rec.line, tip=value, goal=minimum, alarm=value is not None and value < minimum,
                           parts={"combined": value, "limited_by": "tip", "tip_state": "assessed"})


def _run(folder: Path, decision: str | None, *, oracle: bool = False, speedup=None, hold_s: float = 20.0) -> threading.Thread:
    """One session in a thread: the goal at once, `decision` as soon as the scan holds (None: nobody answers)."""
    from copilot.mcp.runner import COMMAND_FILE, demo_scene, run_session

    make_world, make_oracle = demo_scene(n_lines=_N, n_px=_N, change_line=_CHANGE, seed=1, line_rate_hz=4.0)
    worlds = []

    def world(i):
        worlds.append(make_world(i))
        return worlds[-1]

    folder.mkdir(parents=True)
    commands = folder / COMMAND_FILE
    commands.write_text(c.dumps(c.Command("set_goal", _GOAL, source="agent")) + "\n", encoding="utf-8")

    def answer():
        end, watched = time.monotonic() + 30, Session()
        while time.monotonic() < end:
            watched.follow(folder)
            if any(h["hold"] is not None and not h["ended"] for v in watched.views for h in holds(v)):
                with open(commands, "a", encoding="utf-8") as f:
                    f.write(c.dumps(c.Command(decision, {"scan": 0}, source="agent")) + "\n")
                return
            time.sleep(0.02)

    def scan():
        if decision is not None:
            threading.Thread(target=answer, daemon=True).start()
        if oracle:
            run_session(folder, world, make_oracle, hold_s=hold_s, speedup=speedup)
        else:
            run_session(folder, world, lambda header: _Scripted(worlds[-1].truth["tips"]), _quality, blind=True,
                        hold_s=hold_s, speedup=speedup)

    thread = threading.Thread(target=scan, daemon=True)
    thread.worlds = worlds                                # the simulated truth, for part (o)
    thread.start()
    return thread


def _transcript(path: Path, hold: c.Command) -> None:
    """A transcript as Claude Code writes it through a PowerShell redirect (UTF-16), with text that must not be used."""
    at = datetime.datetime.fromtimestamp(hold.args["until_unix"] - hold.args["hold_s"] + 5, datetime.timezone.utc).isoformat()

    def said(*blocks, **more):
        return json.dumps({"type": "assistant", "timestamp": at, "message": {"content": list(blocks)}, **more}, ensure_ascii=False)

    lines = [said({"type": "thinking", "thinking": "private thought"}),
             said({"type": "tool_use", "name": "mcp__scan-copilot__act", "input": {"kind": "exchange_tip"}}),
             said({"type": "thinking", "thinking": "another private thought"}),
             said({"type": "thinking", "thinking": _SAID}, narration_block_indexes=[0]),
             said({"type": "text", "text": "Closing words.\n\nMore."}), "not json"]
    path.write_text("\n".join(lines), encoding="utf-16")


def text_problems(pic: SessionFigure) -> list[str]:
    """Texts of the page that leave it or overlap another one."""
    renderer = pic.fig.canvas.get_renderer()
    boxes = []
    for t in pic.fig.texts:
        if t.get_text().strip():
            shown = t.get_visible()
            t.set_visible(True)
            boxes.append((t.get_text(), t.get_window_extent(renderer)))
            t.set_visible(shown)
    width, height = pic.fig.bbox.width, pic.fig.bbox.height
    bad = [f"outside the page: {s!r}" for s, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > width - 20 or b.y1 > height]
    for i, (s, a) in enumerate(boxes):
        for s2, b in boxes[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 5:
                bad.append(f"overlap: {s!r} and {s2!r}")
    return bad


def _redraw_ms(n: int = 512) -> tuple[float, float]:
    """(median, longest) time in ms to add one line and redraw, at n x n."""
    session, view = Session(), None
    from copilot.viewer.scan_view import ScanView
    view = ScanView()
    view.update([c.ScanHeader("speed", n, n, 1.0, line_rate_hz=3.0, source="afm_sim")])
    session.views.append(view)
    rng, pic, ms = np.random.default_rng(0), SessionFigure(), []
    for k in range(60):
        row = (rng.normal(0, 0.1, n) + 10 * (np.arange(n) % 64 < 12)).astype(np.float32)
        view.update([c.LineRecord(k, 1.0, row, row, t_start_s=k / 3, line_duration_s=1 / 3),
                     c.TrackerRecord(k, 0.0, tip=c.NOMINAL_TIP, tip_confidence=0.5),
                     c.QualityRecord(k, tip=0.9, goal=0.5, parts={"combined": 0.9})])
        t = time.perf_counter()
        pic.draw(session)
        ms.append(1000 * (time.perf_counter() - t))
    return float(np.median(ms[5:])), float(max(ms[5:]))


def check_session(tmp: Path, report) -> None:
    """`report(tag, ok, text)` as in the first version's checks; parts (g) to (p)."""
    def parts(tag: str, ok: dict, text: str) -> None:
        bad = [name for name, good in ok.items() if not good]
        report(tag, not bad, text + (f"; failed: {', '.join(bad)}" if bad else ""))

    # (g) three sessions: exchange, nobody answers, oracle -------------------------------------------------------
    folders = {"exchange": tmp / "exchange", "continue": tmp / "continue", "oracle": tmp / "oracle"}
    threads = [_run(folders["exchange"], "exchange_tip"), _run(folders["continue"], None, hold_s=0.1),
               _run(folders["oracle"], "exchange_tip", oracle=True)]
    for t in threads:
        t.join(60)
    sessions = {name: Session.load(f) for name, f in folders.items()}
    ends = {name: [v.end.reason if v.end else None for v in s.views] for name, s in sessions.items()}
    full = sessions["exchange"]
    parts("g", {"exchange": ends["exchange"] == ["tip_exchange", "complete"], "continue": ends["continue"] == ["complete"],
                "oracle": ends["oracle"] == ["tip_exchange", "complete"],
                "one event": [len(v.events) for v in full.views] == [1, 0]},
          f"three small sessions of {_N} x {_N} px made with the scan runner: ends {ends}")

    # (h) playback: order, holds, causality ------------------------------------------------------------------------
    event = full.views[0].events[0].line
    log_hold = holds(full.views[0])[0]
    playback = Playback(folders["exchange"], speedup=8, slow=4, slow_lines=8, paused_s=1.0, decided_s=2.0, end_s=0.5,
                        compare_s=1.0, start_s=0.5)
    fps, seen, ok = 20, [], {}
    causal = {"lines never go back": True, "nothing from the future": True, "no stale tip": True, "no stale quality": True}
    gap_frames, before = 0, (0, 0)
    for m in playback.moments(fps):
        view = playback.session.views[m.scan]
        seen.append((m, view.lines_done))
        causal["lines never go back"] &= (m.scan, view.lines_done) >= before
        before = (m.scan, view.lines_done)
        causal["nothing from the future"] &= (len(playback.session.views) == m.scan + 1 and bool(view.events) == (
            m.scan == 0 and view.lines_done > event) and all(q.line < view.lines_done for q in view.quality))
        if m.scan == 0 and event < view.lines_done <= event + _GAP:
            gap_frames += 1
            q = quality_now(view)
            causal["no stale tip"] &= tip_now(view) == (None, None)
            causal["no stale quality"] &= q is None or quality_value(q) is None
        told = {r["row"]: r for r in story(playback.session)}["decision"]
        if m.phase == "paused":
            ok["no decision before it is made"] = ok.get("no decision before it is made", True) and told["main"] == ""
        if m.phase == "decided":
            same = (told["main"] == DECISIONS[log_hold["decision"].kind] and told["line"] == log_hold["decision"].line
                    == event + 1 and told["detail"] == "AI agent" and log_hold["decision"].source == "agent")
            ok["decision equals the log"] = ok.get("decision equals the log", True) and same
    phases = [m.phase for m, _ in seen]
    order = [k for i, k in enumerate(phases) if i == 0 or phases[i - 1] != k]
    ends_at = playback.plans[0][0], playback.plans[1][0]
    slow_s = ends_at[0][event] - ends_at[0][event - 8]
    want = 0.5 + 1.0 + 2.0 + 0.5 + 1.0 + (ends_at[0][event] + 3 * slow_s + ends_at[1][-1]) / 8
    from copilot.viewer.__main__ import _same_state
    ok |= causal | {
        "order": order == ["scan", "paused", "decided", "scan", "end", "compare"], "gap seen": gap_frames > 0,
        "hold before the next line": all(n == event + 1 for m, n in seen if m.phase in ("paused", "decided")),
        "hold lengths": (phases.count("paused"), phases.count("decided")) == (fps, 2 * fps),
        "clock": abs(len(seen) / fps - want) < 0.4,
        "ends in the state of the log": all(_same_state(a, b) for a, b in zip(playback.session.views, full.views))}
    parts("h", ok, f"playback goes {' > '.join(order)}; scan 1 pauses after line {event} and leads to scan 2; every frame "
                   f"knows only what was logged; {len(seen) / fps:.1f} s long, {want:.1f} s from the clock and the options")

    # (i) words on screen --------------------------------------------------------------------------------------------
    _transcript(tmp / "agent.jsonl", log_hold["hold"])
    words = read_agent_words(tmp / "agent.jsonl")
    from copilot.viewer.session_play import _frame
    shots, problems = {}, []
    for with_words in (None, words):
        pic = SessionFigure(limits=height_limits(playback.full), words=with_words)
        last = None
        for m in playback.moments(4):
            if (m.phase, m.scan) != last or m.phase == "scan":
                image = _frame(pic, playback.session, m)
                problems += text_problems(pic)
                shots[(with_words is not None, m.scan, m.phase)] = (dict(pic.texts), image.copy())
            last = (m.phase, m.scan)
    text = {k: v[0] for k, v in shots.items()}
    paused, decided = text[(False, 0, "paused")], text[(False, 0, "decided")]
    told = text[(True, 0, "decided")]
    late = text[(False, 1, "end")]
    ok = {"labels": all("simulated" in t and "SIMULATED SCAN" == t["simulated"] for t in text.values()),
          "size and content": all(i.shape == (H, W, 4) and i[..., :3].std() > 15 for _, i in shots.values()),
          "goal": decided["goal_main"] == _GOAL["text"] and paused["goal_main"] == _GOAL["text"],
          "paused": paused["state"] == "PAUSED" and "waiting" in paused["decision_main"].lower() and "note" in paused,
          "decided": decided["decision_main"] == DECISIONS["exchange_tip"],
          "no tip in the gap": "tip_now_none" in paused and "tip_now_radius" not in paused and "quality_value" not in paused,
          "tip is an estimate": late.get("tip_now_tag") == "as delivered, no change found" and late.get("quality_tag", "").startswith("estimate"),
          "quality": late.get("quality_value") == "0.90", "no words without a transcript": not any(
              "quote" in name for k, t in text.items() if not k[0] for name in t),
          "words verbatim": told.get("decision_quote") == _SAID and "after 5 s" in told["decision_detail"],
          "comparison": {"compare_title_0", "compare_title_1"} <= set(text[(False, 1, "compare")]),
          "layout": not problems}
    parts("i", ok, "goal, decision and labels on screen equal the log; after the event the tip and quality panels are empty; "
                   "the agent's words appear only with a transcript, verbatim; no text overlaps"
          + (f" ({problems[0]})" if problems else ""))

    pic = SessionFigure()
    pic.draw(sessions["oracle"])
    oracle = dict(pic.texts)
    problems = text_problems(pic)
    nobody = {r["row"]: r for r in story(sessions["continue"])}
    pic.draw(sessions["continue"])
    after = dict(pic.texts)
    problems += text_problems(pic)
    parts("j", {"truth named": oracle.get("truth") == "DEMO VALUES, TRUE TIP KNOWN" and "oracle" in oracle["sources"]
                and "demo value" in oracle["tip_now_tag"] and "estimate" not in oracle["quality_tag"],
                "default named": nobody["decision"]["main"] == DECISIONS["continue"] and "nobody" in nobody["decision"]["detail"],
                "goal missed": "missed" in nobody["result"]["detail"] and after.get("quality_goal") == "below goal",
                "new tip shown": "tip_now_radius" in after, "layout": not problems},
          "an oracle session says 'demo values, true tip known' and names its sources; a hold nobody answered says so")

    # (k) export ------------------------------------------------------------------------------------------------------
    quick = dict(speedup=40, slow=2, slow_lines=6, paused_s=0.4, decided_s=0.4, end_s=0.2, compare_s=0.4, start_s=0.2)
    frames = sum(1 for _ in Playback(folders["exchange"], **quick).moments(10))
    if find_ffmpeg():
        got = export(folders["exchange"], tmp / "session.mp4", fps=10, **quick)
        n, size = count_frames(got["path"])
        parts("k", {"frames": n == got["frames"] == frames, "size": size == (W, H)},
              f"MP4 read back: {n} frames of {size[0]} x {size[1]}, {n / 10:.1f} s as planned, {got['path'].stat().st_size / 1e3:.0f} kB")
    else:
        print("skip (k) no ffmpeg on this PC: MP4 export not tested", flush=True)
    said: list = []
    got = export(folders["exchange"], tmp / "no_encoder.mp4", fps=10, ffmpeg=None, say=said.append, **quick)
    n, size = count_frames(tmp / "no_encoder.gif")
    pngs = sorted(got["path"].glob("frame_*.png"))
    parts("l", {"png": len(pngs) == frames, "gif": size == (960, 540) and 1 < n <= frames,
                "command": any("ffmpeg -framerate 10" in s and "frame_%05d.png" in s for s in said)},
          f"without an encoder: {len(pngs)} PNG frames, a GIF ({n} frames) and the ffmpeg command")
    five = stills(folders["exchange"], tmp / "stills", words=words)
    from PIL import Image
    sizes = {Image.open(p).size for p in five}
    parts("m", {"five": len(five) == 5 and sizes == {(W, H)}}, f"{len(five)} stills: {', '.join(p.stem for p in five)}")

    # (n) live ----------------------------------------------------------------------------------------------------------
    live = tmp / "live"
    runner = _run(live, "exchange_tip", speedup=12.0)
    followed, times = follow_session(live, interval_s=0.05, timeout_s=20, compare_after_s=0.2)
    runner.join(20)
    median, longest = _redraw_ms()
    parts("n", {"same state": len(followed.views) == 2 and all(_same_state(a, b) for a, b in zip(
                    followed.views, Session.load(live).views)), "drawn often": times["redraws"] > 8,
                "fast enough": math.isfinite(median) and median < 250},
          f"live view of a running session ends in the state of the log ({times['redraws']} redraws); one more line at "
          f"512 x 512 px: {median:.0f} ms median, {longest:.0f} ms longest")

    # (o) the page "check against the truth" ------------------------------------------------------------------------------
    from copilot.viewer.replay import _levelled
    from copilot.viewer.session_figure import truth_frame
    from copilot.viewer.session_play import PAGE_FADE_S, _frames, truth_page
    from copilot.viewer.tip_compare import TipRemover, error_curve, image_error_nm, read_truth, write_truth

    folder = folders["exchange"]
    without = truth_page(Playback(folder, **quick)) is None
    known = threads[0].worlds[0].truth
    write_truth(folder / "truth_000.json", known["tips"], known["surface"])
    playback = Playback(folder, **quick)
    pic = SessionFigure(limits=height_limits(playback.full))
    shown = [(m, image.copy() if m.phase == "truth" else None) for m, image in _frames(playback, pic, 5)]
    live_texts = " ".join(pic.texts.values()).lower()
    phases = [m.phase for m, _ in shown]
    many = int(round(playback.truth_s * 5))
    truth, view = read_truth(folder / "truth_000.json"), full.views[0]
    page = truth_frame(full, truth, limits=height_limits(full))
    problems = text_problems(page)
    first, last = _CHANGE, view.lines_done
    curve = error_curve(view, truth)
    want = {"recorded_nm": image_error_nm(_levelled(view.height_trace), truth.surface, first, last),
            "removed_nm": image_error_nm(TipRemover().update(view), truth.surface, first, last),
            "tip_nm": float(np.nanmedian(curve["estimate"][first:last])) if np.isfinite(curve["estimate"][first:last]).any() else math.nan,
            "tip_nominal_nm": float(np.nanmedian(curve["nominal"][first:last]))}
    words_of = {"recorded_nm": ("recorded_error", "error {:.2f} nm rms"), "removed_nm": ("removed_error", "error {:.2f} nm rms"),
                "tip_nm": ("tip_nm", "{:.1f} nm"), "tip_nominal_nm": ("tip_nominal_nm", "{:.1f} nm")}
    same = {k: np.isclose(page.numbers[k], v, atol=1e-9, equal_nan=True) and page.texts[words_of[k][0]] == (
        "no estimate" if math.isnan(v) else words_of[k][1].format(v)) for k, v in want.items()}
    parts("o", {"only with a truth file": without, "shown last": phases[-many:] == ["truth"] * many and "truth" not in phases[:-many],
                "same page after the fade": all(np.array_equal(i, shown[-1][1]) for _, i in shown[-many + int(round(PAGE_FADE_S * 5)):]),
                "first line and last line": (page.numbers["first"], page.numbers["last"]) == (first, last),
                "numbers": all(same.values()), "labels": page.texts["simulated"] == "SIMULATED SCAN" and "SIMULATION ONLY" in page.texts["truth"],
                "truth not in the live picture": "true surface" not in live_texts and "nm rms" not in live_texts,
                "layout": not problems},
          f"page 'check against the truth' comes last and only with a truth file; its numbers equal tip_compare "
          f"(image {want['recorded_nm']:.2f} -> {want['removed_nm']:.2f} nm, tip {want['tip_nominal_nm']:.1f} -> {want['tip_nm']:.1f} nm)"
          + (f" ({problems[0]})" if problems else ""))
    short = Playback(folder, **(Playback.SHORT | {"paused_s": 0.5, "decided_s": 0.5, "compare_s": 0.5, "truth_s": 1.0}), seconds=12)
    n = sum(1 for _ in _frames(short, pic, 10))
    report("p", abs(n / 10 - 12) < 0.5, f"a video of 12 s was asked for: {n / 10:.1f} s at playback {short.speedup:.1f}x")
    print(f"session files: {tmp}")
