"""Live dashboard: standard library only (runs in any Python, no venv needed).

    python -m skillfactory dashboard --port 8765  ->  http://127.0.0.1:8765

GET /            the page (index.html)
GET /events      Server-Sent Events of ONE run: `_run` (which run), its backlog, `_live`, then its new events.
                 Default: follow the latest run (switches when a new run_start appears). ?run=ID pins a run.
                 Events of other runs (another process, a manual evaluator call) are never mixed in.
GET /api/runs    runs found in runs/events.jsonl
GET /api/report  cost-of-pass per task (?run=ID, default: latest run)
GET /history     history page: every local run (factory, bench, demo) and the best known result per task
GET /api/history the data of that page, rebuilt from runs/events.jsonl
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import bus, config, validation

PAGE = Path(__file__).with_name("index.html")
HISTORY_PAGE = Path(__file__).with_name("history.html")
RUNNING: dict[int, subprocess.Popen] = {}                  # validation step -> process started from the page


def step_log(step: int) -> Path:
    d = config.RUNS / "validation"
    d.mkdir(parents=True, exist_ok=True)
    return d / ("step%02d.log" % step)


def runs(p: Path) -> list[dict]:
    """Runs that have a run_start, oldest first: id, start time, demo or not, tasks, number of events."""
    out, count = {}, {}
    if not p.exists():
        return []
    with p.open("rb") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            r = e.get("run")
            count[r] = count.get(r, 0) + 1
            if e.get("kind") == "run_start":
                out[r] = {"run": r, "ts": e.get("ts"), "fake": e.get("fake"), "model": e.get("model"),
                          "tasks": e.get("tasks", [])}
            elif e.get("kind") == "run_end" and r in out:
                out[r]["ended"] = True
    for r in out.values():
        r["events"] = count.get(r["run"], 0)
    return sorted(out.values(), key=lambda r: r["ts"] or 0)


PRICE = {"in": 4, "out": 20, "cache_r": 0.2, "cache_w": 5}     # $/MTok, claude-opus-5-5 (same as the live page)


def history(p: Path) -> dict:
    """One summary per run, oldest first, plus the best known result per task (demos excluded)."""
    runs: dict = {}
    if not p.exists():
        return {"runs": [], "best": {}}
    with p.open("rb") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            rid, k, ts = e.get("run"), e.get("kind"), e.get("ts")
            R = runs.get(rid)
            if R is None:
                R = runs[rid] = {"run": rid, "start": ts, "end": ts, "kind": "other", "model": None, "via": None,
                                 "tasks": {}, "task_list": [], "llm_calls": 0, "tokens": [0, 0, 0, 0],
                                 "twin_s": 0.0, "ended": False, "events": 0}
            R["events"] += 1
            R["end"] = ts or R["end"]
            if k == "run_start":
                m = e.get("model") or ""
                R["start"], R["model"], R["task_list"] = ts, m, e.get("tasks", [])
                R["kind"] = ("review" if m.startswith("validation") else "demo" if e.get("fake") else
                             "bench" if m.startswith("bench") else "test" if "no LLM" in m else "factory")
            elif k == "run_end":
                R["ended"], R["seconds"] = True, e.get("seconds")
            t = e.get("task")
            T = None
            if t:
                T = R["tasks"].setdefault(t, {"task": t, "it": 0, "reports": [], "checks": [], "outcome": None,
                                              "start_from": False, "rejects": 0, "llm_calls": 0})
                if e.get("it"):
                    T["it"] = max(T["it"], e["it"])
            if e.get("src") == "llm" and k == "answer":
                R["llm_calls"] += 1
                if T:
                    T["llm_calls"] += 1
                R["via"] = e.get("via") or ("fake" if e.get("model") == "fake" else "api")
                if e.get("model") and e.get("model") != "fake":
                    R["model"] = e["model"]
                for i, key in enumerate(("input_tokens", "output_tokens", "cache_read_input_tokens",
                                         "cache_creation_input_tokens")):
                    R["tokens"][i] += e.get(key) or 0
            if not T:
                continue
            if k == "report" and e.get("src") == "evaluator":
                R["twin_s"] += e.get("twin_seconds") or 0
                T["reports"].append({x: e.get(x) for x in ("it", "stage", "seeds", "success_rate", "mean_seconds",
                                                           "score", "fatal")})
            elif k == "check" and e.get("src") == "twin":
                T["checks"].append({x: e.get(x) for x in ("it", "stage", "seed", "ok", "seconds")})
            elif k == "frozen":
                T["outcome"] = "frozen"
            elif k == "give_up":
                T["outcome"] = "gave up"
            elif k == "val_failed":
                T["outcome"] = "val failed"
            elif k == "start_from":
                T["start_from"] = True
            elif k == "reject":
                T["rejects"] += 1
    now = time.time()
    best: dict = {}
    out = []
    for R in runs.values():
        if R["kind"] == "other" and R["events"] < 5:
            continue                                           # stray events (manual evaluator calls)
        tin, tout, tcr, tcw = R.pop("tokens")
        R["cost_usd"] = (tin * PRICE["in"] + tout * PRICE["out"] + tcr * PRICE["cache_r"] + tcw * PRICE["cache_w"]) / 1e6
        R["tokens_out"] = tout
        R["status"] = "done" if R["ended"] else ("running" if now - (R["end"] or 0) < 180 else "interrupted")
        if not R["ended"]:
            R["seconds"] = round((R["end"] or 0) - (R["start"] or 0), 1)
        tasks = []
        for name in (R["task_list"] or []) + [x for x in R["tasks"] if x not in (R["task_list"] or [])]:
            T = R["tasks"].get(name) or {"task": name, "it": 0, "reports": [], "checks": [], "outcome": None,
                                          "start_from": False, "rejects": 0, "llm_calls": 0}
            last = {}
            for rep in T["reports"]:
                last[rep["stage"]] = rep
            train = [r for r in T["reports"] if r["stage"] in ("smoke", "train")]
            T["best_train"] = max((r["success_rate"] or 0 for r in train), default=None)
            T["val"], T["holdout"], T["bench"] = last.get("val"), last.get("holdout"), last.get("bench")
            if T["outcome"] is None:
                T["outcome"] = ("benched" if T["bench"] else "running" if R["status"] == "running" else
                                "interrupted" if T["reports"] or T["it"] else "not started")
            final = T["bench"] or (T["holdout"] if T["outcome"] == "frozen" else None)
            T["final"] = final
            if final and R["kind"] in ("factory", "bench"):
                b = best.get(name)
                if b is None or (final["score"] or 0) > (b["score"] or 0):
                    best[name] = dict(final, run=R["run"], kind=R["kind"], start=R["start"])
            tasks.append(T)
        R["tasks"] = tasks
        out.append(R)
    out.sort(key=lambda r: r["start"] or 0)
    return {"runs": out, "best": best, "now": now}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path in ("/history", "/history.html"):
            return self._send(200, HISTORY_PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/history":
            return self._send(200, json.dumps(history(bus.path()), default=float).encode(), "application/json")
        if u.path == "/api/report":
            from ..journal import report
            run = parse_qs(u.query).get("run", [None])[0]
            return self._send(200, json.dumps(report(run)).encode(), "application/json")
        if u.path == "/api/runs":
            return self._send(200, json.dumps(runs(bus.path())).encode(), "application/json")
        if u.path == "/events":
            return self._events(parse_qs(u.query))
        if u.path == "/api/validation":
            v = validation.view()
            v["running"] = [k for k, p in RUNNING.items() if p.poll() is None]
            return self._send(200, json.dumps(v, ensure_ascii=False).encode(), "application/json")
        if u.path.startswith("/api/validation/log/"):
            p = step_log(int(u.path.rsplit("/", 1)[1]))
            return self._send(200, p.read_bytes() if p.exists() else b"", "text/plain; charset=utf-8")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        """Fixed actions only (no command from the page): run a step's runner, validate, reopen."""
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")                   # api/validation/<action>/<step>
        if len(parts) != 4 or parts[:2] != ["api", "validation"] or not parts[3].isdigit():
            return self._send(404, b"not found", "text/plain")
        action, step = parts[2], int(parts[3])
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if action == "run":
            if step in RUNNING and RUNNING[step].poll() is None:
                msg = "already running"
            else:
                log = step_log(step).open("w")
                RUNNING[step] = subprocess.Popen(
                    [sys.executable, "-u", "-W", "ignore", "-m", "skillfactory", "validation", "run", str(step)],
                    cwd=str(config.ROOT), stdout=log, stderr=subprocess.STDOUT)
                msg = "started"
        elif action == "ok":
            msg = validation.validate(step, str(body.get("note", ""))[:500])
        elif action == "reopen":
            msg = validation.reopen(step)
        else:
            return self._send(404, b"not found", "text/plain")
        self._send(200, json.dumps({"message": msg}, ensure_ascii=False).encode(), "application/json")

    def _sse(self, data: str):
        self.wfile.write(("data: %s\n\n" % data).encode())
        self.wfile.flush()

    def _events(self, q):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        p = bus.path()
        try:
            while not p.exists():                              # wait for the first run
                self.wfile.write(b": waiting\n\n"); self.wfile.flush()
                time.sleep(1)
            pinned = q.get("run", [None])[0]                   # None: follow the latest run
            known = runs(p)
            current = pinned or (known[-1]["run"] if known else None)
            self._sse(json.dumps({"kind": "_run", "run": current, "pinned": bool(pinned)}))
            pos, buf = 0, b""

            def forward(raw: bytes, live: bool):
                nonlocal current
                try:
                    e = json.loads(raw)
                except ValueError:
                    return
                if live and not pinned and e.get("kind") == "run_start" and e.get("run") != current:
                    current = e.get("run")                     # a new run started: follow it
                    self._sse(json.dumps({"kind": "_run", "run": current, "pinned": False}))
                if e.get("run") == current:
                    self._sse(raw.decode())

            with p.open("rb") as f:                            # backlog of the chosen run
                for line in f:
                    if line.strip():
                        forward(line.strip(), live=False)
                pos = f.tell()
            self._sse(json.dumps({"kind": "_live"}))
            beat = time.time()
            while True:
                size = p.stat().st_size
                if size < pos:                                 # file truncated: start over
                    pos = 0
                if size > pos:
                    with p.open("rb") as f:
                        f.seek(pos)
                        chunk = f.read()
                    pos += len(chunk)
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        if line.strip():
                            forward(line.strip(), live=True)
                elif time.time() - beat > 10:
                    self.wfile.write(b": ping\n\n"); self.wfile.flush()
                    beat = time.time()
                else:
                    time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            return


def serve(port: int = 8765):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    print("dashboard: http://127.0.0.1:%d   (events: %s)" % (port, bus.path()))
    srv.serve_forever()
