"""Live web console for the TEM agent: event bus + a tiny local HTTP/SSE server.

    bus = EventBus()
    server = LiveConsole(bus, run_dir, port=8765).start()   # http://127.0.0.1:8765
    bus.publish("log", text="hello")

The page (tem_agent/ui/index.html) subscribes to /events (Server-Sent Events). The
supervisor box on the page POSTs to /control: pause, resume, stop, a note that is
handed to the operator on its next decision, a new task (interactive session), or end.

Stored sessions: the page's "Sessions" panel lists every run under the runs folder
(GET /api/sessions) and replays one in the browser (/?session=<name>, events from
GET /api/sessions/<name>/events, files from /runs/<name>/...).

Browse/replay stored runs without an agent:
    python -m tem_agent.live runs/                   # sessions browser
    python -m tem_agent.live runs/<timestamp>        # open that run directly
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_FILE = Path(__file__).with_name("ui") / "index.html"
_CONTENT_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json",
                  ".jsonl": "application/x-ndjson", ".md": "text/markdown; charset=utf-8",
                  ".log": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8"}


_SESSION_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _tail_text(path: Path, nbytes: int = 65536) -> str:
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - nbytes))
        return f.read().decode("utf-8", "replace")


def session_summary(d: Path) -> dict:
    """Cheap summary of one run directory for the sessions panel (never raises)."""
    info = {"name": d.name, "mtime": round(d.stat().st_mtime, 3), "replayable": (d / "trace.jsonl").is_file(),
            "protocol": None, "passed": None, "steps_total": 0, "steps_passed": 0, "tasks": 0, "tasks_passed": 0,
            "duration_s": None, "cost_usd": None, "lm_calls": None, "frames": 0, "reports": []}
    try:
        run = d / "run.json"
        if run.is_file():
            r = json.loads(run.read_text())
            steps = r.get("steps", [])
            info.update(protocol=r.get("protocol"), passed=r.get("passed"), steps_total=len(steps),
                        steps_passed=sum(x.get("status") == "passed" for x in steps))
            info["reports"].append("report.md")
            fallback = {k: r.get(k) for k in ("duration_s", "cost_usd", "lm_calls")}
        else:
            fallback = {}
        task_ok: dict[str, bool] = {}   # task NN -> passed in any round (refinement rounds: run_taskNN_rK.json)
        for t in sorted(d.glob("run_task*.json")):
            key = re.match(r"run_task(\d+)", t.name).group(1) if re.match(r"run_task(\d+)", t.name) else t.name
            try:
                ok = bool(json.loads(t.read_text()).get("passed"))
            except (OSError, ValueError):
                ok = False
            task_ok[key] = task_ok.get(key, False) or ok
            info["reports"].append(t.name.replace("run_", "report_").replace(".json", ".md"))
        info["tasks"], info["tasks_passed"] = len(task_ok), sum(task_ok.values())
        fr = d / "frames"
        if fr.is_dir():
            info["frames"] = sum(1 for _ in os.scandir(fr))
        tr = d / "trace.jsonl"
        if tr.is_file():
            with tr.open() as f:
                first = json.loads(f.readline() or "{}")
            t0 = first.get("ts_unix")
            if info["protocol"] is None:
                info["protocol"] = first.get("protocol") or ("interactive session" if first.get("kind") == "session_idle"
                                                             else None)
            last_ts = None
            for line in reversed(_tail_text(tr).splitlines()):
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue  # first line of the tail may be cut
                last_ts = last_ts or ev.get("ts_unix")
                if info["cost_usd"] is None and ("cost_total" in ev or "cost_usd" in ev):
                    info["cost_usd"] = ev.get("cost_total", ev.get("cost_usd"))
                    info["lm_calls"] = ev.get("calls_total", ev.get("lm_calls"))
                if last_ts and info["cost_usd"] is not None:
                    break
            if t0 and last_ts:
                info["duration_s"] = round(last_ts - t0, 1)
        for k, v in fallback.items():  # older traces carry no timestamps / totals
            if info[k] is None and v is not None:
                info[k] = v
    except (OSError, ValueError) as e:
        info["error"] = str(e)
    return info


def list_sessions(root: Path, live_name: str | None = None) -> list[dict]:
    if not root or not root.is_dir():
        return []
    out = []
    for d in root.iterdir():
        if d.is_dir() and _SESSION_NAME.match(d.name) and ((d / "trace.jsonl").is_file() or (d / "run.json").is_file()):
            s = session_summary(d)
            s["live"] = d.name == live_name
            out.append(s)
    return sorted(out, key=lambda s: s["name"], reverse=True)


class StopRequested(Exception):
    """Raised inside the agent when the supervisor presses Stop."""


class EventBus:
    """Thread-safe fan-out of agent events to any number of live subscribers.

    Non-streaming events are kept in `history` so a browser that connects late (or
    reloads) sees the whole run. Token deltas are only fanned out live.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._subs: list[queue.Queue] = []
        self.history: list[dict] = []
        self._seq = 0
        self.notes: "queue.Queue[str]" = queue.Queue()
        self.tasks: "queue.Queue[tuple[str, str, dict]]" = queue.Queue()  # ("task", text, opts) | ("end", "", {})
        self.answers: "queue.Queue[dict]" = queue.Queue()             # supervisor answers to agent questions
        self.pending_ask: dict | None = None                          # question waiting for an answer
        self.can_answer = False   # True when a human can answer (console or terminal); else questions are denied
        self.paused = threading.Event()
        self.stop_requested = threading.Event()

    def publish(self, kind: str, **data) -> dict:
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "ts": round(time.time(), 3), "kind": kind, **data}
            if kind != "delta":
                self.history.append(ev)
            subs = list(self._subs)
        for q in subs:
            q.put(ev)
        return ev

    def subscribe(self) -> tuple[list[dict], queue.Queue]:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.append(q)
            return list(self.history), q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    # ----------------------------------------------------------- supervisor controls
    def control(self, action: str, text: str = "", allowed=None, qid: str | None = None, rounds=None) -> str:
        if action == "pause":
            self.paused.set()
        elif action == "resume":
            self.paused.clear()
        elif action == "stop":
            self.stop_requested.set()
            self.paused.clear()
        elif action == "note" and text.strip():
            self.notes.put(text.strip())
        elif action == "task" and text.strip():
            opts = {}
            try:
                if rounds is not None and str(rounds).strip() != "":
                    opts["rounds"] = max(0, min(int(rounds), 10))
            except (TypeError, ValueError):
                pass
            self.tasks.put(("task", text.strip(), opts))
        elif action == "answer":
            pending = self.pending_ask
            if pending is None or (qid and qid != pending["id"]):
                return "no pending question"
            self.answers.put({"id": pending["id"], "allowed": bool(allowed), "text": text.strip()})
            return "ok"  # the agent emits (and traces) the 'answer' event itself
        elif action == "end":
            self.tasks.put(("end", "", {}))
            self.stop_requested.set()
            self.paused.clear()
        else:
            return "ignored"
        self.publish("control", action=action, text=text.strip(),
                     **({"rounds": rounds} if action == "task" and rounds not in (None, "") else {}))
        return "ok"

    def wait_answer(self, qid: str) -> dict:
        """Block until the supervisor answers question `qid` (Stop / End raise StopRequested)."""
        while True:
            if self.stop_requested.is_set():
                raise StopRequested("stopped by supervisor")
            try:
                ans = self.answers.get(timeout=0.3)
            except queue.Empty:
                continue
            if ans["id"] == qid:
                return ans

    def checkpoint(self) -> list[str]:
        """Called by the agent between decisions: honours pause/stop, returns pending notes."""
        announced = False
        while self.paused.is_set() and not self.stop_requested.is_set():
            if not announced:
                self.publish("status", state="paused")
                announced = True
            time.sleep(0.2)
        if announced:
            self.publish("status", state="running")
        if self.stop_requested.is_set():
            raise StopRequested("stopped by supervisor")
        notes = []
        while True:
            try:
                notes.append(self.notes.get_nowait())
            except queue.Empty:
                return notes


class _Handler(BaseHTTPRequestHandler):
    bus: EventBus
    run_dir: Path | None
    runs_root: Path | None = None
    read_only: bool = False

    def log_message(self, *args):  # keep the agent's console clean
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
        if path == "/events":
            return self._sse()
        if path.startswith("/run/") and self.run_dir:
            return self._file(self.run_dir, path[len("/run/"):])
        if self.runs_root is not None:
            live = self.run_dir.name if self.run_dir else None
            if path == "/api/sessions":
                body = json.dumps({"root": str(self.runs_root.resolve()), "live": None if self.read_only else live,
                                   "sessions": list_sessions(self.runs_root, None if self.read_only else live)})
                return self._send(200, body.encode(), "application/json")
            parts = path.split("/")
            if path.startswith("/api/sessions/") and len(parts) == 5 and parts[4] == "events":
                d = self._session_dir(parts[3])
                if d is not None and (d / "trace.jsonl").is_file():
                    events = []
                    for line in (d / "trace.jsonl").read_text().splitlines():
                        try:
                            events.append(json.loads(line))
                        except ValueError:
                            pass  # a run killed mid-write can leave a partial last line
                    return self._send(200, json.dumps(events).encode(), "application/json")
            if path.startswith("/runs/") and len(parts) >= 4:
                d = self._session_dir(parts[2])
                if d is not None:
                    return self._file(d, "/".join(parts[3:]))
        self._send(404, b"not found", "text/plain")

    def _session_dir(self, name: str) -> Path | None:
        from urllib.parse import unquote
        name = unquote(name)
        if not _SESSION_NAME.match(name):
            return None
        d = self.runs_root / name
        return d if d.is_dir() else None

    def _file(self, base: Path, rel: str):
        from urllib.parse import unquote
        target = (base / unquote(rel)).resolve()
        if base.resolve() in target.parents and target.is_file():
            return self._send(200, target.read_bytes(), _CONTENT_TYPES.get(target.suffix, "application/octet-stream"))
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/control":
            return self._send(404, b"not found", "text/plain")
        if self.read_only:
            return self._send(409, b'{"result":"replay is read-only"}', "application/json")
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, b'{"result":"bad json"}', "application/json")
        res = self.bus.control(str(body.get("action", "")), str(body.get("text", ""))[:2000],
                               allowed=body.get("allowed"), qid=body.get("id"), rounds=body.get("rounds"))
        self._send(200, json.dumps({"result": res}).encode(), "application/json")

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        history, q = self.bus.subscribe()
        try:
            hello = {"read_only": self.read_only, "live": not self.read_only, "sessions": self.runs_root is not None}
            self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
            for ev in history:
                self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
            self.wfile.flush()
            last_seq = history[-1]["seq"] if history else 0
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if ev["seq"] <= last_seq:
                    continue  # already sent as part of the history snapshot
                self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.bus.unsubscribe(q)


class LiveConsole:
    def __init__(self, bus: EventBus, run_dir: str | Path | None, host: str = "127.0.0.1", port: int = 8765,
                 read_only: bool = False, runs_root: str | Path | None = None):
        run_dir = Path(run_dir) if run_dir else None
        if runs_root is None and run_dir is not None:
            runs_root = run_dir.parent
        handler = type("Handler", (_Handler,), {"bus": bus, "run_dir": run_dir, "read_only": read_only,
                                                "runs_root": Path(runs_root) if runs_root else None})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.url = f"http://{host}:{self.httpd.server_address[1]}/"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self, open_browser: bool = False, path: str = "") -> "LiveConsole":
        self._thread.start()
        if open_browser:
            webbrowser.open(self.url + path.lstrip("/"))
        return self

    def stop(self):
        self.httpd.shutdown()


def replay(path: str | Path, port: int = 8765, open_browser: bool = True):
    """Serve stored runs read-only: a runs folder (sessions browser) or one run directory (opened directly)."""
    path = Path(path).resolve()
    single = (path / "trace.jsonl").is_file() or (path / "run.json").is_file()
    root = path.parent if single else path
    console = LiveConsole(EventBus(), None, port=port, read_only=True, runs_root=root)
    console.start(open_browser, path=f"?session={path.name}" if single else "")
    print(f"Stored sessions in {root} at {console.url}" + (f"?session={path.name}" if single else "")
          + "  (Ctrl+C to quit)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        console.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Browse and replay stored agent sessions in the console")
    ap.add_argument("run_dir", nargs="?", default=str(Path(__file__).resolve().parent.parent / "runs"),
                    help="a runs folder (browser) or one run directory (default: ./runs)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    replay(a.run_dir, a.port, not a.no_browser)
