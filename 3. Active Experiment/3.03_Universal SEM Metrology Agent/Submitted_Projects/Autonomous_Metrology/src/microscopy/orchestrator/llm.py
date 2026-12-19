"""LLM backends for the agent. All return the Messages API response as a plain dict.

    AnthropicLLM   real Claude API (needs ANTHROPIC_API_KEY, or `ant auth login`)
    RecordingLLM   wraps another backend and saves every response to a JSON cassette
    ReplayLLM      plays a cassette back: offline, free, deterministic
    ScriptedLLM    hand-written tool calls: unit tests and demos (NOT a real Claude transcript)

The agent only touches dicts, so swapping backends never changes the loop.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

from microscopy import config

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLM(Protocol):
    def create(self, *, system: list[dict], tools: list[dict], messages: list[dict]) -> dict: ...


class AnthropicLLM:
    """Claude Opus 5.5 via the beta Messages endpoint (needed for server-side refusal fallbacks).

    Thinking is always adaptive on Opus 5.5; depth and latency are set by `effort` (config.LLM_EFFORT).
    `fallbacks="default"`: if a safety classifier declines, the API re-runs the request on a fallback
    model inside the same call (set fallbacks=False to turn that off).
    """

    def __init__(self, model: str = config.LLM_MODEL, effort: str = config.LLM_EFFORT, fast: bool = config.LLM_FAST,
                 max_tokens: int = config.LLM_MAX_TOKENS, fallbacks: bool = True):
        import anthropic
        from dotenv import load_dotenv

        load_dotenv()  # ANTHROPIC_API_KEY may live in .env (README); an exported variable wins
        # A key not scoped to one workspace needs the workspace id on every request (else 400).
        ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        headers = {"anthropic-workspace-id": ws} if ws else None
        self.client = anthropic.Anthropic(default_headers=headers)  # ANTHROPIC_API_KEY or `ant auth login`
        self.model, self.effort, self.fast, self.max_tokens, self.fallbacks = model, effort, fast, max_tokens, fallbacks

    def create(self, *, system: list[dict], tools: list[dict], messages: list[dict]) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model, "max_tokens": self.max_tokens, "system": system, "tools": tools,
            "messages": messages, "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},  # auto-cache the growing conversation prefix
        }
        if self.fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        if self.fast:
            kwargs["speed"] = "fast"
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**kwargs)
        out = resp.to_dict(mode="json", exclude_none=True)
        out["_latency_s"] = round(time.monotonic() - t0, 3)
        out["_request_id"] = getattr(resp, "_request_id", None)
        return out


class RecordingLLM:
    def __init__(self, inner: LLM, path: str | Path):
        self.inner, self.path, self.responses = inner, Path(path), []

    def create(self, **kw) -> dict:
        out = self.inner.create(**kw)
        self.responses.append(out)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.responses, indent=1))
        return out


class ReplayLLM:
    def __init__(self, path: str | Path):
        self.responses = json.loads(Path(path).read_text())
        self.i = 0

    def create(self, **kw) -> dict:
        if self.i >= len(self.responses):
            raise RuntimeError(f"cassette exhausted after {self.i} responses")
        out = self.responses[self.i]
        self.i += 1
        return out


class ScriptedLLM:
    """Plays a fixed list of turns. Each turn: ("text", "...") | (tool_name, {input}) | list of those.

    After the script ends it says it is done (end_turn). Records the requests it got in `.requests`.
    """

    def __init__(self, turns: list):
        self.turns = list(turns)
        self.requests: list[dict] = []
        self._ids = itertools.count()

    def create(self, **kw) -> dict:
        self.requests.append(copy.deepcopy(kw))  # snapshot: the agent keeps appending to messages
        if not self.turns:
            return _msg([{"type": "text", "text": "done"}], "end_turn")
        turn = self.turns.pop(0)
        steps = turn if isinstance(turn, list) else [turn]
        content = []
        for name, arg in steps:
            if name == "text":
                content.append({"type": "text", "text": arg})
            elif name == "refusal":
                return _msg([], "refusal")
            else:
                content.append({"type": "tool_use", "id": f"toolu_{next(self._ids):04d}", "name": name, "input": arg})
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        return _msg(content, stop)


def _msg(content: list[dict], stop: str) -> dict:
    return {"id": "msg_scripted", "type": "message", "role": "assistant", "model": "scripted", "content": content,
            "stop_reason": stop, "usage": {"input_tokens": 0, "output_tokens": 0}, "_latency_s": 0.0}


def demo_script(challenge_id: str) -> list:
    """A plausible tool sequence for demos and the dashboard example. Not produced by Claude."""
    return [
        [("text", "Reading the instrument state first."), ("get_state", {})],
        [("text", "Gun transmission is low; bring the beam up and focus."), ("ensure_imaging", {}),
         ("align_column", {})],
        ("autofocus", {}),
        [("text", "Search the stage for the target."), ("run_stage", {"name": "locate"})],
        ("acquire_view", {}),
        [("text", "Measure with the module's method."), ("run_stage", {"name": "measure"})],
        ("propose_submit", {"value": None, "confidence": 0.1,
                            "why": f"demo: measure-stage value for {challenge_id}; baseline methods, low confidence"}),
    ]
