"""Demo of the scan co-pilot session: one simulated scan with a tip event, and who decides about it.

    python -m copilot.mcp.demo --serve-only --session FOLDER     only the scan; attach Claude Code (README.md)
    python -m copilot.mcp.demo --rule --goal high-quality        a fixed rule decides: exchange, fresh scan
    python -m copilot.mcp.demo --rule --goal overview            the same event, the same rule: continue
    python -m copilot.mcp.demo --selfcheck                       runner, server and a scripted MCP client
    python -m copilot.mcp.demo --selfcheck-real                  the same loop with the real parts (`check_real`)

(each through `conda run --no-capture-output -n microhack`, from the repo root)

The rule is the baseline beside the agent: during a hold, exchange the tip if the quality alarm is on (and not due
to the error within the lines, which a fresh tip does not cure), else continue. It needs the goal as a number; turning the operator's words into that number is the agent's part.
Tip, event and quality come from an oracle that reads the simulated truth (`runner.OracleEstimator`), or with
`--brain real` from the tracker, the quality score and the speed planner (`copilot.mcp.real`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from copilot import contracts as c
from copilot.mcp.runner import COMMAND_FILE, RUNNER, add_scan_options, fill_scan_options, run_demo_scan

REPO = Path(__file__).resolve().parents[2]
GOALS = {"high-quality": {"text": "high quality: an image good enough to measure feature sizes", "min_quality": 0.75},
         "overview": {"text": "overview: only where the features are, ghosts do not matter", "min_quality": 0.3}}


def scan_command(session, *options) -> list[str]:
    return [sys.executable, "-m", "copilot.mcp.demo", "--serve-only", "--session", str(session), *map(str, options)]


# ----------------------------------------------------------------------------------------------------------
# rule baseline
# ----------------------------------------------------------------------------------------------------------
def rule(quality_alarm: bool, limited_by: str | None = None) -> str:
    return "exchange_tip" if quality_alarm and limited_by != "within" else "continue"


def run_rule(args, session: Path) -> int:
    """The scan in its own process, the rule here, the session folder between them."""
    from copilot.mcp.server import Session

    s = Session(session)
    fill_scan_options(args)
    options = ["--brain", args.brain, "--lines", args.lines, "--pixels", args.pixels, "--line-rate", args.line_rate, "--speedup",
               args.speedup, "--hold", args.hold, "--default-action", args.default_action, "--seed", args.seed]
    if args.change_line is not None:
        options += ["--change-line", args.change_line]
    s.send("set_goal", GOALS[args.goal], source="rule")
    proc = subprocess.Popen(scan_command(session, *options), cwd=REPO)
    try:
        while proc.poll() is None:
            s.refresh()
            if s.state == "holding":
                q = s.views[-1].quality[-1]
                decision = rule(q.alarm, q.parts.get("limited_by"))
                print(f"rule: quality {q.parts.get('combined', q.tip)}, minimum {q.goal}: {decision}", flush=True)
                ident = s.send(decision, None, source="rule")
                while s.outcome(ident) is None and proc.poll() is None:
                    time.sleep(0.05)
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    s.refresh()
    ends = [v.end.reason if v.end else "no end record" for v in s.views]
    print(f"scans ended: {', '.join(ends)}\nlogs: {session}", flush=True)
    return proc.returncode


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
class _Check:
    def __init__(self):
        self.fails: list[str] = []

    def __call__(self, tag: str, parts: dict, text: str) -> None:
        bad = [name for name, ok in parts.items() if not ok]
        print(f"{'FAIL' if bad else 'ok  '} ({tag}) {text}" + (f"\n     failed: {', '.join(bad)}" if bad else ""),
              flush=True)
        if bad:
            self.fails.append(tag)


def _server_parameters(session: Path, through_conda: bool):
    """The server's start command: as in the README through `conda run`, or with this interpreter directly
    (this process already runs in the activated env)."""
    from mcp import StdioServerParameters

    tail = ["-m", "copilot.mcp.server", "--session", str(session)]
    if through_conda:
        env_name = os.environ.get("CONDA_DEFAULT_ENV", "microhack")
        return StdioServerParameters(command=os.environ["CONDA_EXE"], cwd=str(REPO), env=dict(os.environ), args=[
            "run", "--no-capture-output", "--cwd", str(REPO), "-n", env_name, "python", *tail])
    return StdioServerParameters(command=sys.executable, args=tail, cwd=str(REPO), env=dict(os.environ))


async def _scenario(name: str, session: Path, children: list, errlog, through_conda: bool) -> dict:
    """A scripted client plays the agent. Only tool calls here; the logs are checked by the caller."""
    import anyio
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    got: dict = {}

    async def call(client, tool, **arguments):
        result = await client.call_tool(tool, arguments)
        texts = [b.text for b in result.content if b.type == "text"]
        got["image"] = next((b for b in result.content if b.type == "image"), None)
        return (texts[0] if texts else ""), bool(result.isError)

    async def ok(client, tool, **arguments):
        text, error = await call(client, tool, **arguments)
        if error:
            raise RuntimeError(f"{tool} failed: {text}")
        return json.loads(text)

    t0 = time.perf_counter()
    async with stdio_client(_server_parameters(session, through_conda), errlog=errlog) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            got["start_s"] = time.perf_counter() - t0
            got["tools"] = {t.name: t for t in (await client.list_tools()).tools}
            t = time.perf_counter()
            got["quiet"] = await ok(client, "wait_for_event", timeout_s=0.5)      # no scan yet
            got["quiet_s"] = time.perf_counter() - t
            got["goal"] = await ok(client, "set_goal", **GOALS[name])
            bad = {"min_quality": await call(client, "set_goal", text="x", min_quality=7),
                   "empty goal": await call(client, "set_goal", text=" ", min_quality=0.5),
                   "timeout": await call(client, "wait_for_event", timeout_s=-1),
                   "no scan": await call(client, "act", kind="stop")}

            proc = subprocess.Popen(scan_command(session, "--lines", 96, "--pixels", 96, "--line-rate", 4,
                                                 "--speedup", 4, "--hold", 30), cwd=REPO, stdout=errlog, stderr=errlog)
            children.append(proc)
            with anyio.fail_after(40):
                while (await ok(client, "get_status"))["state"] == "no_scan_yet":
                    await anyio.sleep(0.2)
                bad["kind"] = await call(client, "act", kind="explode")
                bad["argument"] = await call(client, "act", kind="set_speed", args={"line_rate_hz": "fast"})
                bad["gain limit"] = await call(client, "act", kind="set_gains", args={"Ki": 1e6})
                bad["not holding"] = await call(client, "act", kind="continue")
                got["bad"] = bad
                got["speed"] = await ok(client, "act", kind="set_speed", args={"line_rate_hz": 5.0})
                got["gains"] = await ok(client, "act", kind="set_gains", args={"Ki": 4500})
                # the event happens while nobody is waiting: the next wait must still report it
                while (await ok(client, "get_status"))["state"] != "holding":
                    await anyio.sleep(0.2)
                t = time.perf_counter()
                got["news"] = await ok(client, "wait_for_event", timeout_s=20)
                got["news_s"] = time.perf_counter() - t
                got["status"] = await ok(client, "get_status")
                got["png"] = got["image"]
                got["again"] = await ok(client, "wait_for_event", timeout_s=0.5)  # nothing twice
                alarm = any(e["type"] == "quality_alarm" for e in got["news"]["events"])
                got["decision"] = rule(alarm)
                bad["rescan"] = await call(client, "act", kind="rescan")          # this world cannot go back
                bad["long reason"] = await call(client, "act", kind="continue", reason="x" * 300)
                bad["tuning too late"] = await call(client, "tune_settings")
                bad["report too early"] = await call(client, "save_report", text="x" * 100)
                got["act"] = await ok(client, "act", kind=got["decision"], reason="Reason of the check.")
                got["ends"] = []
                while True:
                    news = await ok(client, "wait_for_event", timeout_s=30)
                    got["ends"] += news["events"]
                    if news["state"] == "finished":
                        break
                got["final"] = await ok(client, "get_status")
                got["over"] = await call(client, "act", kind="stop")
                got["facts"] = await ok(client, "get_report_facts")
                line = got["facts"]["scans"][0]["events"][0]["line"]
                got["report"] = await ok(client, "save_report", text=f"## Result\nThe tip changed at line {line} of scan 1. " + "Words without a number. " * 4 + "Quality 0.987.")
                got["asked"] = (await ok(client, "get_status")).get("please")
    got["total_s"] = time.perf_counter() - t0
    return got


def _check_scenario(check: _Check, name: str, got: dict, session: Path) -> None:
    from copilot.viewer.scan_view import ScanView

    tag = name
    tools = got["tools"]
    check(f"{tag}: tools", {"exactly seven": sorted(tools) == ["act", "get_report_facts", "get_status", "save_report", "set_goal", "tune_settings", "wait_for_event"],
                            "described": all(len(t.description or "") > 200 for t in tools.values())},
          f"server started and initialised in {got['start_s']:.1f} s, tools: {', '.join(sorted(tools))}")
    bad = got["bad"]
    check(f"{tag}: bad arguments", {k: err and len(text) < 400 for k, (text, err) in bad.items()},
          f"{len(bad)} wrong calls refused with a readable error, e.g. \"{bad['gain limit'][0]}\"")
    news, st = got["news"], got["status"]
    kinds = [e["type"] for e in news["events"]]
    high = name == "high-quality"
    import base64
    png = base64.b64decode(got["png"].data) if got["png"] is not None else b""
    check(f"{tag}: timeout and events", {
        "timeout kept": got["quiet"]["timed_out"] and 0.4 < got["quiet_s"] < 3,
        "earlier event not missed": kinds == (["tip_event", "quality_alarm"] if high else ["tip_event"]),
        "reported at once": got["news_s"] < 3, "nothing twice": got["again"]["timed_out"] and not got["again"]["events"],
        "holding": news["state"] == "holding" and news["hold"]["seconds_left"] > 0},
        f"timeout after {got['quiet_s']:.2f} s; the event from before the call came back at once: {kinds}, "
        f"state {news['state']}, {news.get('hold', {}).get('seconds_left')} s left")
    tip = st["tip"]
    check(f"{tag}: status", {
        "tip": tip["against_nominal"]["changed"] and len(tip["extra_contacts"]) == 1,
        "quality": st["quality"]["alarm"] == high and 0 < st["quality"]["tip"] < 0.75,
        "goal": st["goal"] == GOALS[name], "settings": st["scan_info"]["line_rate_hz"] == 5.0
        and st["scan_info"]["gains"]["Ki"] == 4500, "oracle named": "oracle" in st["sources"]["tip"],
        "picture": png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20000},
        f"line {st['lines_done']} of {st['lines_total']}, tip with {len(tip['extra_contacts'])} extra contact, "
        f"quality {st['quality']['tip']} against {st['quality']['min_quality']}, picture {len(png) / 1e3:.0f} kB")

    views = [ScanView.from_log(p) for p in sorted(session.glob("scan_*.jsonl"))]
    first, last = views[0], views[-1]
    agent = [(r.kind, r.line) for r in first.commands if r.source == "agent"]
    hold = [r for r in first.commands if r.source == RUNNER and r.kind == "hold"]
    ends = [v.end.reason if v.end else None for v in views]
    event_line = first.events[0].line if first.events else -9
    parts = {
        "one event": len(first.events) == 1 and first.events[0].kind == "double_tip",
        "alarm": any(q.alarm for q in first.quality) == high,
        "held before the next line": len(hold) == 1 and hold[0].line == event_line + 1,
        "commands logged": [k for k, _ in agent] == ["set_goal", "set_speed", "set_gains", got["decision"]]
        and agent[-1][1] == event_line + 1,
        "settings reached the instrument": any(a.line_rate_hz == 5.0 for a in first.actions)
        and any((a.gains or {}).get("Ki") == 4500 for a in first.actions),
        "client saw the ends": [e["reason"] for e in got["ends"] if e["type"] == "scan_end"] == ends,
        "session over": got["final"]["state"] == "finished" and got["over"][1],
        "reason logged": next(r for r in first.commands if r.source == "agent" and r.kind == got["decision"]).args["reason"] == "Reason of the check."
        == got["facts"]["scans"][0]["decisions"][0]["reason"],
        "report": "save_report" in got["final"]["please"] and got["asked"] is None and got["report"]["numbers_not_in_the_facts"] == ["0.987"]}
    if high:
        parts |= {"end reasons": ends == ["tip_exchange", "complete"], "old scan stopped": first.lines_done == event_line + 1,
                  "fresh tip": bool(last.tips) and all(t == c.NOMINAL_TIP for t in last.tips) and not last.events,
                  "no alarm on the fresh tip": not any(q.alarm for q in last.quality),
                  "same goal": last.quality[-1].goal == GOALS[name]["min_quality"],
                  "second scan whole": last.lines_done == last.header.n_lines}
    else:
        parts |= {"end reasons": ends == ["complete"], "whole": first.lines_done == first.header.n_lines}
    check(f"{tag}: logs", parts, f"event at line {event_line}, decision {got['decision']}, scans ended: "
                                 f"{', '.join(map(str, ends))} (scenario {got['total_s']:.0f} s)")


def _refused(f, *args) -> bool:
    try:
        f(*args)
    except ValueError:
        return True
    return False


def _check_default(check: _Check, folder: Path) -> None:
    """Without an agent the hold runs out; broken, refused and late commands do not stop the scan."""
    from copilot.mcp.runner import demo_scene, run_session
    from copilot.viewer.scan_view import ScanView

    class Planner:                                        # the shape of copilot.control.speed, nothing more
        def plan(self, line, last):
            return c.Action(line=line, line_rate_hz=3.0)

    scene = demo_scene(n_lines=24, n_px=48, change_line=10)
    folder.mkdir()
    lines = ["{broken", json.dumps({"type": "message", "text": "x"}),
             c.dumps(c.Command("exchange_tip", {"scan": 5, "id": "late"}, source="test")),
             c.dumps(c.Command("set_gains", {"Ki": "high"}, source="test"))]
    (folder / COMMAND_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    t = time.perf_counter()
    reasons = run_session(folder, *scene, planner=Planner(), hold_s=0.5, speedup=None)
    dt = time.perf_counter() - t
    stopped = run_session(folder / "stop", *scene, hold_s=0.1, speedup=None, default_action="stop")
    v = ScanView.from_log(folder / "scan_000.jsonl")
    by = [(r.kind, r.args.get("by")) for r in v.commands if r.source == RUNNER and r.line and r.kind != "set_goal"]
    refused = [m.text for m in v.messages if "refused" in m.text or "unreadable" in m.text]
    check("no agent", {"continues": reasons == ["complete"] and v.lines_done == 24, "waited": dt >= 0.5,
                       "logged": by == [("hold", None), ("continue", None), ("hold_end", "timeout")],
                       "four bad commands": len(refused) == 4, "planner used": len(v.actions) == 24,
                       "default stop": stopped == ["stopped"]},
          f"hold time ran out: default continue (or stop if chosen) applied and logged; {len(refused)} broken, late "
          f"or wrong commands refused with a message; a speed planner plugs in")

    # a first suggestion is logged and changes nothing; without a planned hold it is refused
    from copilot.mcp.runner import check_command
    check("suggestion", {"kept": check_command("suggest", {"decision": "exchange_tip"}) == {"decision": "exchange_tip"},
                         "wrong decision refused": _refused(check_command, "suggest", {"decision": "set_gains"})},
          "suggest takes only the three decisions")
    # the hold before the first line: settings take effect from line 0, the scan starts by itself when nobody answers
    (folder / "start").mkdir()
    lines = [c.dumps(c.Command(k, a, source="agent")) for k, a in (("exchange_tip", {}), ("set_speed", {"line_rate_hz": 6.0}), ("continue", {"hold": 0}))]
    (folder / "start" / COMMAND_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_session(folder / "start", *scene, hold_s=0.0, speedup=None, wait_start=20.0)
    ended = run_session(folder / "alone", *scene, hold_s=0.0, speedup=None, wait_start=0.1, default_action="stop")
    w, alone = (ScanView.from_log(folder / n / "scan_000.jsonl") for n in ("start", "alone"))
    check("hold before the start", {"settings from line 0": w.actions[0].line == 0 and w.actions[0].line_rate_hz == 6.0, "exchange refused": any("nothing has been scanned" in m.text for m in w.messages),
                                    "whole scan": w.lines_done == 24, "starts alone": alone.lines_done == alone.events[0].line + 1 < 24 and ended == ["stopped"]},
          "the scan waits for its settings before line 0; without an answer it starts by itself")
    # a hold put off until the new tip is measured: after decide_after lines, or at a quality alarm before that
    from copilot.mcp.server import Session
    got = {}
    for name, minimum in (("later", 0.0), ("alarm", 0.99)):
        run_session(folder / name, *demo_scene(n_lines=40, n_px=48, change_line=10), hold_s=0.1, speedup=None, decide_after=6,
                    goal={"text": name, "min_quality": minimum})
        server = Session(folder / name)
        server.refresh()
        w = server.views[0]
        got[name] = (w.events[0].line, [r.line for r in w.commands if r.kind == "hold"], [r.args["before_line"] for r in w.commands if
                     r.kind == "hold_planned"], [n["type"] for n in server.news if n["type"] != "scan_end"], server.planned)
    # the optional methods of a world that drives an instrument
    calls = []

    class Instrument:
        def __init__(self, world):
            self.world, self.header = world, world.header

        def step(self, action=None):
            return self.world.step(action)

        def pop_messages(self):
            return [c.Message("from the world", source="world")] if self.world.line == 1 else []

    for name in ("pause", "resume", "close"):
        setattr(Instrument, name, lambda self, name=name: calls.append(name))
    run_session(folder / "hooks", lambda i: Instrument(scene[0](i)), lambda w: scene[1](w.world), hold_s=0.0, speedup=None)
    w = ScanView.from_log(folder / "hooks" / "scan_000.jsonl")
    check("instrument hooks", {"order": calls == ["pause", "resume", "close"], "message logged": sum(m.source == "world" for m in w.messages) == 1},
          f"calls {calls}")
    (e, held, due, news, left), (e2, held2, due2, _, _) = got["later"], got["alarm"]
    check("hold put off", {"waits": held == due == [e + 6], "agent told twice": news == ["tip_event", "decision_needed"],
                           "nothing left open": left is None, "an alarm holds at once": held2 == [e2 + 1] and due2 == []},
          f"with decide_after=6 the event at line {e} leads to a hold before line {held}; a quality alarm holds at once")


def selfcheck() -> int:
    import anyio
    import psutil

    t0 = time.perf_counter()
    check = _Check()
    me = psutil.Process()
    before = {p.pid for p in me.children(recursive=True)}
    children: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(prefix="copilot_mcp_", ignore_cleanup_errors=True) as tmp:
        err_path = Path(tmp) / "stderr.txt"
        with open(err_path, "w", encoding="utf-8") as errlog:
            try:
                _check_default(check, Path(tmp) / "default")
                for name in GOALS:
                    session = Path(tmp) / name
                    session.mkdir()
                    conda = name == "high-quality" and bool(os.environ.get("CONDA_EXE"))
                    print(f"     {name}: server started " + ("through conda run" if conda else "with this interpreter"),
                          flush=True)
                    got = anyio.run(_scenario, name, session, children, errlog, conda)
                    _check_scenario(check, name, got, session)
            except Exception as err:
                check("run", {repr(err): False}, "a scenario broke off")
                import traceback
                traceback.print_exc()
            for p in children:
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    pass
            codes = [p.returncode for p in children]
            # server processes by the pid they reported: found also if their parent is gone
            errlog.flush()
            text = err_path.read_text(encoding="utf-8", errors="replace")
            pids = [int(s.rsplit(" ", 1)[1]) for s in text.splitlines() if "MCP server, session" in s]
            end = time.monotonic() + 5
            while True:
                left = [p for p in me.children(recursive=True) if p.pid not in before]
                left += [psutil.Process(i) for i in pids if psutil.pid_exists(i)]
                if not left or time.monotonic() > end:
                    break
                time.sleep(0.1)
            names = [str(p) for p in left]
            for p in left:                                # only processes started here
                try:
                    p.kill()
                except psutil.Error:
                    pass
            check("processes", {"none left: " + "; ".join(names): not left, "two servers seen": len(pids) == 2,
                                "scan processes ended cleanly": codes == [0, 0]},
                  f"scan processes returned {codes}, servers {pids} gone")
        if check.fails:
            print("----- output of the child processes\n" + err_path.read_text(encoding="utf-8", errors="replace"))
    print(f"     {time.perf_counter() - t0:.0f} s")
    if check.fails:
        print(f"FAILED: {', '.join(check.fails)}")
        return 1
    print("all checks passed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m copilot.mcp.demo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve-only", action="store_true", help="only run the scan; decisions come from outside")
    mode.add_argument("--rule", action="store_true", help="run the scan and let the rule baseline decide")
    mode.add_argument("--selfcheck", action="store_true", help="with the oracle")
    mode.add_argument("--selfcheck-real", action="store_true", help="with the tracker, the score and the planner")
    ap.add_argument("--session", help="session folder, new or without scan logs (default: a new temporary folder)")
    ap.add_argument("--goal", choices=tuple(GOALS), default="high-quality", help="goal for --rule")
    add_scan_options(ap)
    args = ap.parse_args(argv)
    if args.selfcheck:
        return selfcheck()
    if args.selfcheck_real:
        from copilot.mcp.check_real import selfcheck_real

        return selfcheck_real(args.tip_model)
    session = Path(args.session).resolve() if args.session else Path(tempfile.mkdtemp(prefix="copilot_session_"))
    if any(session.glob("scan_*.jsonl")):
        ap.error(f"{session} already holds scan logs: use a new folder or move them away")
    session.mkdir(parents=True, exist_ok=True)
    if args.rule:
        return run_rule(args, session)
    print(f"session folder: {session}", flush=True)
    try:
        run_demo_scan(args, session)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
