"""Every step of an agent run as events: written to a .txt trace and pushed to live listeners (the GUI).

The Tracer is a LangChain callback handler, so it sees every model call, streamed token, reasoning
summary delta and tool call of every role. The loop adds its own events (step, skills, routing,
training, verdict) through tracer.emit(). The API never returns the raw chain of thought: with
thinking display "summarized" the reasoning events carry the model's reasoning summary.
"""

import glob
import json
import os
import queue
import threading
import time

from langchain_core.callbacks import BaseCallbackHandler


class Tracer(BaseCallbackHandler):
    def __init__(self, txt_path):
        os.makedirs(os.path.dirname(os.path.abspath(txt_path)), exist_ok=True)
        self.txt_path, self.history, self.listeners = txt_path, [], []
        self._lock = threading.Lock()
        self._runs = {}  # run_id -> role, so tokens and tools are tagged with the role that made them

    # ------------------------------------------------------------------ events out

    def emit(self, kind, **data):
        ev = {"t": round(time.time(), 3), "kind": kind, **data}
        with self._lock:
            self.history.append(ev)
            with open(self.txt_path, "a", encoding="utf-8") as fh:
                fh.write(_line(ev))
            for q in list(self.listeners):
                q.put(ev)
        return ev

    def listen(self):
        """A queue that gets the full history first, then every new event."""
        q = queue.Queue()
        with self._lock:
            for ev in self.history:
                q.put(ev)
            self.listeners.append(q)
        return q

    # ------------------------------------------------------------------ LangChain callbacks

    def _role(self, run_id, parent_run_id=None, metadata=None):
        role = (metadata or {}).get("mh3_role") or self._runs.get(parent_run_id) or self._runs.get(run_id) or "?"
        self._runs[run_id] = role
        return role

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kw):
        role = self._role(run_id, parent_run_id, metadata)
        n = sum(len(m) for m in messages)
        self.emit("llm_start", role=role, model=(metadata or {}).get("ls_model_name"), messages=n)

    def on_llm_new_token(self, token, *, chunk=None, run_id, **kw):
        role = self._runs.get(run_id, "?")
        content = getattr(getattr(chunk, "message", None), "content", None)
        if isinstance(content, list):  # Anthropic content blocks: text, thinking, tool_use deltas
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "thinking" and b.get("thinking"):
                    self.emit("reasoning", role=role, text=b["thinking"])
                elif b.get("type") == "text" and b.get("text"):
                    self.emit("token", role=role, text=b["text"])
                elif b.get("type") in ("tool_use", "input_json_delta") and b.get("partial_json"):
                    self.emit("tool_args", role=role, text=b["partial_json"])
        elif token:
            self.emit("token", role=role, text=token)

    def on_llm_end(self, response, *, run_id, **kw):
        usage = {}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (AttributeError, IndexError):
            pass
        self.emit("llm_end", role=self._runs.get(run_id, "?"), tokens_in=usage.get("input_tokens", 0),
                  tokens_out=usage.get("output_tokens", 0))

    def on_llm_error(self, error, *, run_id, **kw):
        self.emit("llm_error", role=self._runs.get(run_id, "?"), error=f"{type(error).__name__}: {error}"[:500])

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, metadata=None, **kw):
        role = self._role(run_id, parent_run_id, metadata)
        self.emit("tool_start", role=role, tool=(serialized or {}).get("name") or kw.get("name"), input=str(input_str)[:4000])

    def on_tool_end(self, output, *, run_id, **kw):
        text = getattr(output, "content", output)
        self.emit("tool_end", role=self._runs.get(run_id, "?"), output=str(text)[:4000])

    def on_tool_error(self, error, *, run_id, **kw):
        self.emit("tool_error", role=self._runs.get(run_id, "?"), error=str(error)[:1000])

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kw):
        self._role(run_id, parent_run_id, metadata)  # carry the role down to nested runs


def watch_training(tracer, runs_dir, stop, since):
    """Tail the newest train.log under runs_dir started after `since`, as 'train' events, until stop is set."""
    path, pos = None, 0
    while not stop.wait(1.0):
        if path is None:
            logs = [p for p in glob.glob(os.path.join(runs_dir, "*", "train.log")) if os.path.getmtime(p) >= since]
            if not logs:
                continue
            path = max(logs, key=os.path.getmtime)
            tracer.emit("train_log", path=path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            fh.seek(pos)
            for line in fh.read().splitlines():
                if line.strip():
                    tracer.emit("train", line=line)
            pos = fh.tell()


def _line(ev):
    stamp = time.strftime("%H:%M:%S", time.localtime(ev["t"]))
    rest = {k: v for k, v in ev.items() if k not in ("t", "kind")}
    if ev["kind"] in ("token", "reasoning", "tool_args"):
        return f"{stamp} {ev['kind']:<10} [{rest.get('role')}] {json.dumps(rest.get('text'))}\n"
    return f"{stamp} {ev['kind']:<10} {json.dumps(rest, default=str)}\n"
