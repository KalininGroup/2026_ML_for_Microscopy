"""DSPy language model backed by the local `claude` CLI (Claude Code, print mode).

Every DSPy call becomes one stateless `claude -p` subprocess:

    claude -p --input-format stream-json --output-format stream-json --verbose
           --tools "" --system-prompt <...> --no-session-persistence ...

The request is streamed in on stdin as one Anthropic-style user message, so
images (screenshots) travel as base64 `image` content blocks. Built-in tools,
MCP servers, settings files and CLAUDE.md discovery are all switched off: the
CLI is used purely as a multimodal LM, and DSPy owns prompting and parsing.
"""

from __future__ import annotations

import base64
import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import dspy
from dspy.lm15 import (
    ImagePart,
    Message,
    Response,
    ServerError,
    TextPart,
    TimeoutError as LMTimeoutError,
    TransportError,
    Usage,
)

# Places the CLI is commonly installed, tried after $CLAUDE_CLI and $PATH.
_CANDIDATES = [
    "~/.local/bin/claude",
    "~/.claude/local/claude",
    "~/.npm-global/bin/claude",
    "/usr/local/bin/claude",
]
_EXTENSION_GLOBS = [
    "~/.var/app/com.vscodium.codium/data/codium/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.vscode-oss/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude",
]


def find_claude_cli() -> str:
    """Locate a runnable `claude` executable."""
    env = os.environ.get("CLAUDE_CLI")
    if env:
        return env
    found = shutil.which("claude")
    if found:
        return found
    for cand in _CANDIDATES:
        p = Path(cand).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    for pattern in _EXTENSION_GLOBS:
        for m in sorted(glob.glob(os.path.expanduser(pattern)), reverse=True):  # newest version first
            if os.access(m, os.X_OK):
                return m
    raise FileNotFoundError(
        "Could not find the `claude` CLI. Install Claude Code or set CLAUDE_CLI=/path/to/claude.")


def _system_text(system) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system
    return "\n\n".join(p.text for p in system if isinstance(p, TextPart))


def _image_block(part: ImagePart) -> dict:
    media_type = part.media_type or "image/png"
    if part.data is not None:
        data = part.data
    elif part.path is not None:
        data = base64.b64encode(Path(part.path).read_bytes()).decode()
    elif part.url and part.url.startswith("data:"):
        header, data = part.url.split(",", 1)
        media_type = header[5:].split(";")[0] or media_type
    elif part.url:
        return {"type": "image", "source": {"type": "url", "url": part.url}}
    else:
        raise ValueError("ImagePart without data/path/url cannot be sent to the claude CLI")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _content_blocks(request) -> list[dict]:
    """Flatten the whole conversation into one user turn of content blocks.

    stream-json input accepts user turns only; earlier assistant turns (e.g.
    DSPy few-shot demos) are inlined as clearly-labelled text.
    """
    blocks: list[dict] = []
    multi = len(request.messages) > 1
    for msg in request.messages:
        if multi:
            blocks.append({"type": "text", "text": f"[{msg.role}]"})
        for part in msg.parts:
            if isinstance(part, TextPart):
                if part.text:
                    blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(_image_block(part))
            elif getattr(part, "text", None):
                blocks.append({"type": "text", "text": part.text})
    return blocks


class ClaudeCLIEngine:
    """lm15 engine: one Request -> one `claude -p` run -> one Response."""

    def __init__(self, model: str = "sonnet", cli_path: str | None = None, timeout: float = 300,
                 effort: str | None = None, extra_args: list[str] | None = None):
        self.model = model
        self.cli_path = cli_path or find_claude_cli()
        self.timeout = timeout
        self.effort = effort
        self.extra_args = list(extra_args or [])
        # An empty, private working directory so no CLAUDE.md / project config leaks in.
        self._cwd = tempfile.mkdtemp(prefix="claude-cli-lm-")
        self.total_cost_usd = 0.0
        self.calls = 0
        # Optional live hooks (e.g. for the web console):
        #   on_start()                         - an LM call begins
        #   on_delta(kind, text)               - kind is "text" or "thinking", streamed as generated
        #   on_complete(info: dict)            - call finished (duration, cost)
        self.on_start = None
        self.on_delta = None
        self.on_complete = None

    def _argv(self, system: str | None) -> list[str]:
        argv = [
            self.cli_path, "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose",
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--model", self.model,
            "--system-prompt", system or "You are a helpful assistant.",
        ]
        if self.effort:
            argv += ["--effort", self.effort]
        if self.on_delta is not None:
            argv.append("--include-partial-messages")
        return argv + self.extra_args

    def _run(self, argv: list[str], stdin_text: str) -> tuple[dict | None, int, str]:
        """Run the CLI, forwarding streamed text/thinking deltas to `on_delta` as they arrive."""
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, bufsize=1, cwd=self._cwd)
        except OSError as e:
            raise TransportError(f"could not start claude CLI: {e}", provider="claude-cli") from e
        stderr_chunks: list[str] = []
        err_reader = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True)
        err_reader.start()
        timed_out = threading.Event()

        def _kill():
            timed_out.set()
            proc.kill()

        timer = threading.Timer(self.timeout, _kill)
        timer.start()
        result = None
        try:
            proc.stdin.write(stdin_text)
            proc.stdin.close()
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                etype = event.get("type")
                if etype == "stream_event" and self.on_delta is not None:
                    ev = event.get("event") or {}
                    if ev.get("type") == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta":
                            self._safe_cb(self.on_delta, "text", d.get("text", ""))
                        elif d.get("type") == "thinking_delta":
                            self._safe_cb(self.on_delta, "thinking", d.get("thinking", ""))
                elif etype == "result":
                    result = event
            proc.wait()
        finally:
            timer.cancel()
            err_reader.join(timeout=2)
        if timed_out.is_set():
            raise LMTimeoutError(f"claude CLI timed out after {self.timeout}s", provider="claude-cli")
        return result, proc.returncode, "".join(stderr_chunks)

    @staticmethod
    def _safe_cb(cb, *args):
        try:
            cb(*args)
        except Exception:
            pass  # a UI listener must never break an LM call

    def complete(self, request) -> Response:
        payload = {"type": "user", "message": {"role": "user", "content": _content_blocks(request)}}
        argv = self._argv(_system_text(request.system))
        t0 = time.time()
        if self.on_start is not None:
            self._safe_cb(self.on_start)
        result, returncode, stderr = self._run(argv, json.dumps(payload) + "\n")
        if result is None:
            raise ServerError(f"claude CLI produced no result (exit {returncode}): {stderr[-2000:]}",
                              provider="claude-cli")
        if result.get("is_error"):
            raise ServerError(f"claude CLI error: {result.get('result') or result.get('subtype')}",
                              provider="claude-cli")

        self.calls += 1
        self.total_cost_usd += float(result.get("total_cost_usd") or 0.0)
        if self.on_complete is not None:
            self._safe_cb(self.on_complete, {"model": self.model, "duration_s": round(time.time() - t0, 2),
                                             "cost_usd": result.get("total_cost_usd"),
                                             "total_cost_usd": self.total_cost_usd, "calls": self.calls})
        u = result.get("usage") or {}
        cache_read = int(u.get("cache_read_input_tokens") or 0)
        cache_write = int(u.get("cache_creation_input_tokens") or 0)
        inp = int(u.get("input_tokens") or 0) + cache_read + cache_write
        out = int(u.get("output_tokens") or 0)
        usage = Usage(input_tokens=inp, output_tokens=out, cache_read_tokens=cache_read,
                      cache_write_tokens=cache_write)
        return Response(
            id=result.get("session_id"),
            model=f"claude-cli/{self.model}",
            message=Message.assistant([TextPart(result.get("result") or "")]),
            finish_reason="stop",
            usage=usage,
            provider_data={"duration_s": round(time.time() - t0, 2),
                           "total_cost_usd": result.get("total_cost_usd")},
        )

    def close(self):
        shutil.rmtree(self._cwd, ignore_errors=True)


class ClaudeCLILM(dspy.BaseLM):
    """`dspy.configure(lm=ClaudeCLILM("sonnet"))` — the claude CLI as a DSPy LM.

    `model` is anything `claude --model` accepts: an alias (sonnet, opus,
    haiku) or a full model id. Sampling options (temperature, max_tokens) are
    not exposed by the CLI and are ignored.
    """

    def __init__(self, model: str = "sonnet", cli_path: str | None = None, timeout: float = 300,
                 effort: str | None = None, cache: bool = False, num_retries: int = 2, **kwargs):
        engine = ClaudeCLIEngine(model=model, cli_path=cli_path, timeout=timeout, effort=effort)
        super().__init__(model=f"claude-cli/{model}", cache=cache, num_retries=num_retries,
                         engine=engine, **kwargs)

    @property
    def total_cost_usd(self) -> float:
        return self.engine.total_cost_usd
