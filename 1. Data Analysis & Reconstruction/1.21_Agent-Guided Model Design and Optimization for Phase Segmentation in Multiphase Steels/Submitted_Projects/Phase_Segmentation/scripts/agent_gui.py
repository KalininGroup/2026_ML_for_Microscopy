"""Agent console: start a B2/B3 run, pick the models, and watch every step live in the browser.

    python scripts/agent_gui.py                 # http://127.0.0.1:8765
    python scripts/agent_gui.py --demo          # scripted LLM + fake 20 s training: no key, no GPU, no cost

Every event (tokens, reasoning summaries, tool calls, skills, routing, training lines, verdicts) is also
written to results/agent_traces/<track>-<time>.txt. On the hub, open it through the Jupyter proxy
(/user/<you>/proxy/8765/) or an SSH tunnel. Standard library only: no web framework to install.
"""

import argparse
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from mh3.agent.loop import TRIES, AgentLoop  # noqa: E402
from mh3.agent.models import B2_MODEL, B3_DEFAULTS, PRICES, ROLES  # noqa: E402
from mh3.agent.trace import Tracer  # noqa: E402

PAGE = os.path.join(REPO, "src", "mh3", "agent", "gui", "index.html")
STATE = {"tracer": None, "thread": None}


# ---------------------------------------------------------------- demo mode (no key, no GPU)

DEMO_CARDS = [
    ({"key": "martensite_weight", "value": "2"}, "recall_martensite",
     "Thin martensite islands are under-segmented; weighting the minority class should recover them."),
    ({"key": "augment", "value": "flips+brightness"}, "iou_martensite",
     "Contrast varies between fields; brightness jitter should make the boundary decision less contrast-bound."),
    ({"key": "postprocess", "value": "closing"}, "small_regions_missed",
     "Fragmented predictions inside islands look like holes; a closing should merge them."),
    ({"key": "loss", "value": "focal+dice"}, "iou_martensite",
     "Errors concentrate on boundary pixels; focal loss puts more weight on hard pixels."),
]


def demo_factory():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Demo(GenericFakeChatModel):
        streaming: bool = True
        thinking: str = ""

        def bind_tools(self, tools, **kw):
            return self

        def _stream(self, messages, stop=None, run_manager=None, **kw):
            msg = next(self.messages)
            parts = [("thinking", w + " ") for w in (self.thinking.split() if msg.tool_calls else [])]
            parts += [("text", w + " ") for w in (msg.content or "").split()]
            for kind, w in parts:
                block = {"type": kind, kind: w}
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=[block]))
                if run_manager:
                    run_manager.on_llm_new_token(w, chunk=chunk)
                time.sleep(0.03)
                yield chunk
            usage = {"input_tokens": 1800 + 40 * len(messages), "output_tokens": 30 + 2 * len(parts),
                     "total_tokens": 0}  # plausible numbers so the usage panel moves in the demo
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=usage))
            if msg.tool_calls:
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": 0}
                    for c in msg.tool_calls]))

    n = {"main": 0}

    def tc(name, args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"d{time.time_ns()}"}])

    def factory(name, role, meter):
        if role == "main":
            change, metric, why = DEMO_CARDS[n["main"] % len(DEMO_CARDS)]
            n["main"] += 1
            think = (f"The logbook and the error pattern point at {metric}. One change at a time keeps the "
                     f"result interpretable. {why} I expect a gain above the seed noise band.")
            card = {"changes": [change], "hypothesis": f"If {change['key']} = {change['value']}, then {metric} "
                    f"improves, because: {why}", "metric": metric,
                    "direction": "down" if metric == "small_regions_missed" else "up", "expected_size": 0.01,
                    "falsified_if": f"{metric} moves less than the noise band or the wrong way",
                    "own_reasoning": why}
            msgs, final = [tc("submit_card", card)], "Card submitted."
        elif role == "critic":
            think = "Single change, falsifiable prediction, metric matches the mechanism. Method is sound."
            msgs, final = [tc("submit_review", {"verdict": "go", "issues": []})], "Go."
        else:
            think = "Compare against the noise band first, then look at where the errors sit."
            msgs = [tc("submit_analysis", {"observations": ["change vs reference is shown in the verdict"],
                                           "candidate_causes": ["the changed setting", "seed noise"],
                                           "next_question": "does the effect hold at the boundary pixels?"})]
            final = "Analysis submitted."
        return Demo(messages=iter(msgs + [AIMessage(content=final)]), thinking=think, callbacks=[meter], streaming=True,
                    metadata={"mh3_role": role, "ls_model_name": name})
    return factory


def demo_runner(config, track, seed=0, results_dir=None, **kw):
    """Writes a train.log epoch by epoch for 20 s, then returns a score near B0."""
    from mh3.runner import RunResult
    run_dir = os.path.join(results_dir, "runs", f"{track}-demo-{time.strftime('%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    loss = 0.62
    with open(os.path.join(run_dir, "train.log"), "w") as log:
        for ep in range(1, 21):
            loss *= 0.93 + random.random() * 0.03
            log.write(f"epoch {ep} steps {ep * 36} loss {loss:.4f} t {ep * 24}/480s\n")
            log.flush()
            time.sleep(1.0)
    iou = 0.803 + random.gauss(0.004, 0.006)
    per = [{"id": f"f{i}", "iou_martensite": iou + random.gauss(0, 0.03), "frac_pred": 0.3 + random.gauss(0, 0.03),
            "frac_gt": 0.3 + random.gauss(0, 0.03)} for i in range(20)]
    return RunResult(os.path.basename(run_dir), "ok", {"iou_martensite": iou, "frac_mae_pp": 2.9 + random.gauss(0, 0.2),
                                                       "recall_martensite": 0.86 + random.gauss(0, 0.01),
                                                       "per_image": per}, 480.0, 20.0, None, run_dir)


# ---------------------------------------------------------------- server

def start_run(opts, args):
    track = opts.get("track", "B2")
    results = args.results_dir or os.path.join(REPO, "results", "agent_gui" if not args.demo else "agent_demo")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    traces = os.path.join(results, "traces") if args.demo else os.path.join(REPO, "results", "agent_traces")
    tracer = Tracer(os.path.join(traces, f"{track}-{stamp}.txt"))
    tracer.emit("run_config", track=track, demo=args.demo, options=opts, trace=tracer.txt_path)
    kw = {}
    if args.demo:
        kw = {"model_factory": demo_factory(), "runner": demo_runner}
        results = os.path.join(results, stamp)  # a fresh logbook per demo run
    elif opts.get("fake_run"):
        from run_agent import fake_runner
        kw = {"runner": fake_runner}
        results = os.path.join(results, "fake-" + stamp)
    else:
        results = os.path.join(results, f"{track}-{stamp}")  # a fresh logbook per run: the loop resumes an existing one
    if os.environ.get("MH3_REMOTE_GPU") and not opts.get("fake_run"):
        from mh3.remote import remote_health, remote_runner
        kw["runner"] = remote_runner  # training on the remote GPU (Colab), the LLM side stays here
        tracer.emit("remote_gpu", url=os.environ["MH3_REMOTE_GPU"], **remote_health())
    lit = None
    if opts.get("literature") and not args.demo:
        from mh3.literature import LiteratureSession, load_env_file
        load_env_file()
        lit = LiteratureSession(track)
    loop = AgentLoop(track, lit=lit, tries=int(opts.get("tries", TRIES)), b2_model=opts.get("b2_model") or None,
                     role_models=opts.get("role_models") or None, results_dir=results, tracer=tracer,
                     log=lambda m: tracer.emit("log", text=m), **kw)

    def go():
        try:
            loop.run_track()
        except Exception as e:  # shown in the GUI and the trace, never a silent dead thread
            tracer.emit("crash", error=f"{type(e).__name__}: {e}")
        tracer.emit("done")
    STATE["tracer"], STATE["thread"] = tracer, threading.Thread(target=go, daemon=True)
    STATE["thread"].start()
    return tracer


def make_handler(args):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.path = self.path.split("?", 1)[0]  # the page reads its own query (?upto=, ?track=)
            if self.path in ("/", "/index.html"):
                body = open(PAGE, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/meta":
                running = bool(STATE["thread"] and STATE["thread"].is_alive())
                self._json({"models": list(PRICES), "prices": PRICES, "roles": ROLES, "tries": TRIES,
                            "b2_default": B2_MODEL, "b3_defaults": {r: m for r, (m, _) in B3_DEFAULTS.items()},
                            "demo": args.demo, "running": running})
            elif self.path == "/api/trace" and STATE["tracer"]:
                body = open(STATE["tracer"].txt_path, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition",
                                 f"attachment; filename={os.path.basename(STATE['tracer'].txt_path)}")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                if not STATE["tracer"]:
                    return self._json({"error": "no run yet"}, 404)
                q = STATE["tracer"].listen()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        try:
                            ev = q.get(timeout=15)
                            self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                        except Exception:  # queue.Empty: keep the connection alive
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/api/start":
                return self._json({"error": "not found"}, 404)
            if STATE["thread"] and STATE["thread"].is_alive():
                return self._json({"error": "a run is already going (one GPU job at a time)"}, 409)
            opts = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if opts.get("track") not in ("B2", "B3"):
                return self._json({"error": "track must be B2 or B3"}, 400)
            tracer = start_run(opts, args)
            self._json({"ok": True, "trace": tracer.txt_path})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--demo", action="store_true", help="scripted LLM and fake training: no key, no GPU")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for run_agent.fake_runner
    print(f"agent console on http://{args.host}:{args.port}" + (" (demo)" if args.demo else ""))
    ThreadingHTTPServer((args.host, args.port), make_handler(args)).serve_forever()


if __name__ == "__main__":
    main()
