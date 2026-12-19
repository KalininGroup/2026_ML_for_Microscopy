"""Train on a remote GPU (Colab) while the agent runs on the laptop.

On the GPU machine (the Colab notebook starts this, behind a tunnel):
    python -m mh3.remote serve --port 8800 --token <secret>

On the laptop, set MH3_REMOTE_GPU=<tunnel url> and MH3_REMOTE_TOKEN=<secret>; the agent console
(scripts/agent_gui.py) then passes remote_runner to the loop instead of mh3.runner.run_experiment
(scripts/run_agent.py does not: it always trains on its own machine). Same signature,
same RunResult: the loop does not know the difference. train.log is mirrored into the laptop's
runs/<run_id>/ as it grows, so the console's training view works unchanged.

The worker runs only mh3.runner.run_experiment with a validated menu config: no shell, no code.
One job at a time (one GPU). Run folders are new per run on both sides, never overwritten.
Standard library only.
"""

import argparse
import base64
import dataclasses
import glob
import hmac
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mh3.config import validate_config


# ---------------------------------------------------------------- worker (GPU side)

class Worker:
    def __init__(self, token, results_dir, runner=None):
        if runner is None:
            from mh3.runner import run_experiment as runner
        self.token, self.results_dir, self.runner = token, results_dir, runner
        self.jobs, self.lock = {}, threading.Lock()

    def busy(self):
        return any(j["state"] == "running" for j in self.jobs.values())

    def start(self, body):
        cfg = validate_config(body["config"])  # ValueError -> 400
        with self.lock:
            if self.busy():
                return None
            jid = uuid.uuid4().hex[:12]
            job = self.jobs[jid] = {"state": "running", "since": time.time(), "result": None, "log": None}

        def go():
            try:
                res = self.runner(cfg, body["track"], seed=int(body.get("seed", 0)), idea=body.get("idea", ""),
                                  sources=body.get("sources", []), actor=body.get("actor", "remote"),
                                  results_dir=self.results_dir)
                job["result"] = dataclasses.asdict(res)
            except Exception as e:  # reported to the client as a failed try, never a dead job
                job["result"] = {"run_id": None, "status": "failed", "val": None, "gpu_seconds": 0.0,
                                 "wall_seconds": 0.0, "error": f"worker: {type(e).__name__}: {e}", "run_dir": ""}
            job["state"] = "done"
        threading.Thread(target=go, daemon=True).start()
        return jid

    def status(self, jid, pos):
        job = self.jobs.get(jid)
        if job is None:
            return None
        if job["log"] is None:  # the run folder appears once run_experiment has made it
            logs = [p for p in glob.glob(os.path.join(self.results_dir, "runs", "*", "train.log"))
                    if os.path.getmtime(p) >= job["since"] - 1]
            job["log"] = max(logs, key=os.path.getmtime) if logs else None
        out = {"state": job["state"], "run_id": None, "log": "", "pos": pos}
        if job["log"]:
            out["run_id"] = os.path.basename(os.path.dirname(job["log"]))
            with open(job["log"], encoding="utf-8", errors="replace") as fh:
                fh.seek(pos)
                out["log"], out["pos"] = fh.read(), fh.tell()
        if job["state"] == "done":
            out["result"] = job["result"]
            run_dir = job["result"].get("run_dir") or ""
            out["files"] = {n: open(os.path.join(run_dir, n)).read() for n in
                            ("config.json", "job.json", "train_meta.json", "scores_val.json", "result.json")
                            if run_dir and os.path.exists(os.path.join(run_dir, n))}
            # error maps are PNGs the analyst reads as images on the agent's machine, so they travel as base64
            out["blobs"] = {os.path.relpath(f, run_dir).replace(os.sep, "/"): base64.b64encode(open(f, "rb").read()).decode()
                            for f in glob.glob(os.path.join(run_dir, "error_maps_val", "*.png"))} if run_dir else {}
        return out

    def health(self):
        import subprocess
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip() if os.path.exists("/usr/bin/nvidia-smi") else ""
        try:
            import torch
            tv = torch.__version__
        except ImportError:
            tv = None
        return {"ok": True, "gpu": gpu or "none", "torch": tv, "busy": self.busy(), "results_dir": self.results_dir}


def make_handler(worker):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self):
            if hmac.compare_digest(self.headers.get("X-Token", ""), worker.token):
                return True
            self._json({"error": "bad token"}, 401)
            return False

        def do_GET(self):
            if not self._authed():
                return
            path, _, query = self.path.partition("?")
            if path == "/health":
                return self._json(worker.health())
            if path.startswith("/job/"):
                pos = int(dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("pos", 0))
                st = worker.status(path[5:], pos)
                return self._json(st) if st else self._json({"error": "no such job"}, 404)
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._authed():
                return
            if self.path != "/run":
                return self._json({"error": "not found"}, 404)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                jid = worker.start(body)
            except (ValueError, KeyError) as e:
                return self._json({"error": f"bad job: {e}"}, 400)
            if jid is None:
                return self._json({"error": "a training run is already going (one GPU job at a time)"}, 409)
            self._json({"job": jid})
    return H


def serve(port, token, results_dir, runner=None, host="127.0.0.1"):
    srv = ThreadingHTTPServer((host, port), make_handler(Worker(token, results_dir, runner)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------------------------------------------------------- client (laptop side)

def _call(url, token, data=None, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"X-Token": token, "Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def remote_health(url=None, token=None):
    return _call((url or os.environ["MH3_REMOTE_GPU"]).rstrip("/") + "/health",
                 token or os.environ["MH3_REMOTE_TOKEN"])


def remote_runner(config, track, seed=0, idea="", sources=(), actor="human", results_dir=None,
                  poll_s=3.0, give_up_s=2400, **_ignored):
    """Drop-in for mh3.runner.run_experiment. Raises if the worker can't be reached at the start
    (no try is used up); once a job runs, network hiccups are retried until give_up_s."""
    from mh3.runner import REPO, RunResult
    url, token = os.environ["MH3_REMOTE_GPU"].rstrip("/"), os.environ["MH3_REMOTE_TOKEN"]
    cfg = validate_config(config)
    t0 = time.perf_counter()
    jid = _call(url + "/run", token, {"config": cfg, "track": track, "seed": seed, "idea": idea,
                                      "sources": list(sources), "actor": actor})["job"]
    runs = os.path.join(results_dir or os.environ.get("MH3_RESULTS", os.path.join(REPO, "results")), "runs")
    local, pos, last_ok = None, 0, time.time()
    while True:
        try:
            st = _call(f"{url}/job/{jid}?pos={pos}", token)
            last_ok = time.time()
        except (urllib.error.URLError, OSError, ValueError):
            if time.time() - last_ok > give_up_s:
                return RunResult(None, "failed", None, 0.0, time.perf_counter() - t0,
                                 f"lost contact with the remote GPU for {give_up_s} s (job {jid})", "")
            time.sleep(poll_s)
            continue
        if st.get("run_id") and local is None:
            local = os.path.join(runs, st["run_id"])
            os.makedirs(local)  # a new folder per run: an existing one is an error, never overwritten
        if local and st["log"]:
            with open(os.path.join(local, "train.log"), "a", encoding="utf-8") as fh:
                fh.write(st["log"])
        pos = st["pos"]
        if st["state"] == "done":
            time.sleep(1.5)  # the console's log watcher reads every 1 s and stops when we return
            break
        time.sleep(poll_s)
    r = st["result"]
    if local:
        for rel, data in st.get("blobs", {}).items():
            os.makedirs(os.path.join(local, os.path.dirname(rel)), exist_ok=True)
            with open(os.path.join(local, rel), "wb") as fh:
                fh.write(base64.b64decode(data))
        for name, text in st.get("files", {}).items():
            with open(os.path.join(local, name), "w", encoding="utf-8") as fh:
                fh.write(text)
    return RunResult(r["run_id"], r["status"], r["val"], r["gpu_seconds"], time.perf_counter() - t0,
                     r["error"], local or "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8800)
    s.add_argument("--token", required=True)
    s.add_argument("--results-dir", default=os.environ.get("MH3_RESULTS", "results"))
    a = ap.parse_args()
    serve(a.port, a.token, a.results_dir)
    print(f"remote GPU worker on 127.0.0.1:{a.port}, results in {a.results_dir}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
