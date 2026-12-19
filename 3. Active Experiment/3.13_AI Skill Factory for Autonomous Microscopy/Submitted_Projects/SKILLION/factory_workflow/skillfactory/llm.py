"""Block `llm`: one Claude call per iteration (cached system prompt, adaptive thinking). FakeLLM returns a
placeholder skill so the whole architecture runs without an API key (demo / dashboard / tests)."""
from __future__ import annotations

import random
import time

from . import bus

MAX_TOKENS = 64000
# $/MTok (input, output, cache read, 5-min cache write), from the pricing page. An unknown model (for example a
# server-side fallback) is priced at the most expensive row, so the guard over- rather than under-counts.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20, 5.0), "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
          "claude-fable-5-2": (8.0, 40.0, 0.20, 10.0)}
WORST = (10.0, 50.0, 1.0, 12.5)


class BudgetExhausted(RuntimeError):
    """The API budget guard stopped the run: no further paid call is made."""


class SpendGuard:
    """Hard cap on API spend, shared by every factory process (the ledger is a file in runs/).

    - FACTORY_MAX_USD (required for --via api): the most this machine may spend, normally the prepaid credit
      balance of the organization. A call is refused if the ledger plus the worst case of one call would pass it.
    - A billing refusal from the API (credit balance too low, spend limit reached, payment required) writes a
      stop file: every later call, in this process or another, is refused until the file is removed by hand."""

    def __init__(self):
        import os
        from . import config
        cap = os.environ.get("FACTORY_MAX_USD")
        if not cap:
            raise RuntimeError("API mode needs FACTORY_MAX_USD (the credit balance to stay within), e.g. "
                               "FACTORY_MAX_USD=20 python -m skillfactory run ...")
        self.cap = float(cap)
        self.ledger = config.RUNS / "api_spend.json"
        self.stop = config.RUNS / "API_STOPPED"

    def spent(self) -> float:
        import json
        try:
            return float(json.loads(self.ledger.read_text())["usd"])
        except (OSError, ValueError, KeyError):
            return 0.0

    @staticmethod
    def worst_call(input_chars: int) -> float:
        i, o = WORST[0], WORST[1]
        return (input_chars / 2.5 * i + MAX_TOKENS * o) / 1e6    # ~2.5 chars/token: generous; images on top below

    def before(self, content: list, system: str):
        if self.stop.exists():
            raise BudgetExhausted("API stopped earlier: %s (delete it to allow calls again)" % self.stop.read_text())
        chars = len(system) + sum(len(c.get("text", "")) for c in content) + 2000 * sum(c.get("type") == "image" for c in content)
        need = self.worst_call(chars)
        if self.spent() + need > self.cap:
            raise BudgetExhausted("API budget: spent $%.2f of $%.2f, next call could cost up to $%.2f"
                                  % (self.spent(), self.cap, need))

    def add(self, model: str, u) -> float:
        import fcntl, json, time as _t
        p = PRICES.get(model, WORST)
        g = lambda k: getattr(u, k, 0) or 0
        usd = (g("input_tokens") * p[0] + g("output_tokens") * p[1] + g("cache_read_input_tokens") * p[2]
               + g("cache_creation_input_tokens") * p[3]) / 1e6
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger, "a+") as f:                     # locked read-modify-write (several processes)
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                d = json.loads(f.read() or "{}")
            except ValueError:
                d = {}
            d["usd"] = round(float(d.get("usd", 0)) + usd, 6)
            d["calls"] = int(d.get("calls", 0)) + 1
            d["cap"], d["updated"] = self.cap, _t.strftime("%Y-%m-%d %H:%M:%S")
            f.seek(0); f.truncate(); f.write(json.dumps(d))
        return usd

    def refused(self, ex: Exception):
        """Turn a billing refusal into a permanent stop; let other errors through unchanged."""
        import anthropic
        text = str(ex).lower()
        billing = isinstance(ex, tuple(getattr(anthropic, n) for n in (
            "PaymentRequiredError", "EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError",
            "OrganizationOnHoldError") if hasattr(anthropic, n)))
        billing = billing or any(s in text for s in ("credit balance", "spend limit", "billing", "purchase credits"))
        if billing:
            self.stop.write_text("%s: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), str(ex)[:300]))
            raise BudgetExhausted("API refused for billing, run stopped: %s" % str(ex)[:300]) from ex


class ClaudeLLM:
    def __init__(self, model: str, effort: str):
        import anthropic
        self.guard = SpendGuard()                              # before the client: no cap, no call
        self.client = anthropic.Anthropic()                    # ANTHROPIC_API_KEY or `ant auth login`
        self.model, self.effort = model, effort

    def ask(self, system: str, content: list) -> str:
        self.guard.before(content, system)
        bus.status("llm", "busy", self.model)
        t0 = time.time()
        try:
            with self.client.beta.messages.stream(
                model=self.model, max_tokens=MAX_TOKENS,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",   # a declined request is retried
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}],
                thinking={"type": "adaptive"}, output_config={"effort": self.effort},
            ) as stream:
                msg = stream.get_final_message()
        except Exception as ex:
            bus.status("llm", "fail", "API error")
            self.guard.refused(ex)
            raise
        usd = self.guard.add(msg.model, msg.usage)
        bus.emit("llm", None, "spend", usd=round(usd, 4), total_usd=round(self.guard.spent(), 4), cap_usd=self.guard.cap)
        u = msg.usage
        bus.emit("llm", "orchestrator", "answer", model=msg.model, stop_reason=msg.stop_reason,
                 input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                 cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                 cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                 seconds=round(time.time() - t0, 1))
        bus.status("llm", "idle")
        if msg.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError("Claude stopped: %s" % msg.stop_reason)
        return "".join(b.text for b in msg.content if b.type == "text")


class ClaudeCodeLLM:
    """Same model, through the local Claude Code CLI (`claude -p`): uses the Claude subscription the CLI is
    logged in with, no API key. One call = one headless session with no tools, no MCP and no saved session;
    images are passed as-is (stream-json input). Cost fields are what the CLI reports (notional on a plan)."""

    def __init__(self, model: str, effort: str, timeout_s: float = 1800):
        import shutil
        self.exe = shutil.which("claude")
        if not self.exe:
            raise RuntimeError("`claude` (Claude Code CLI) not found in PATH")
        self.model, self.effort, self.timeout = model, effort, timeout_s

    def ask(self, system: str, content: list) -> str:
        import json, subprocess, tempfile
        bus.status("llm", "busy", "%s (Claude Code)" % self.model)
        t0 = time.time()
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        cmd = [self.exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--model", self.model, "--effort", self.effort, "--system-prompt", system,
               "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--max-turns", "1"]
        with tempfile.TemporaryDirectory() as cwd:              # no project CLAUDE.md picked up
            r = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True,
                               timeout=self.timeout, cwd=cwd)
        res = None
        for line in r.stdout.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "result":
                res = e
        if res is None or res.get("is_error"):
            bus.status("llm", "fail", "Claude Code error")
            raise RuntimeError("claude -p failed (rc %s): %s" % (r.returncode, (res or {}).get("result")
                                                                  or r.stderr[-500:] or r.stdout[-500:]))
        u = res.get("usage") or {}
        models = list((res.get("modelUsage") or {}).keys())
        bus.emit("llm", "orchestrator", "answer", model=(models[0] if models else self.model), via="claude-code",
                 stop_reason=res.get("subtype"), input_tokens=u.get("input_tokens", 0),
                 output_tokens=u.get("output_tokens", 0),
                 cache_read_input_tokens=u.get("cache_read_input_tokens", 0) or 0,
                 cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0) or 0,
                 cli_cost_usd=res.get("total_cost_usd"), seconds=round(time.time() - t0, 1))
        bus.status("llm", "idle")
        return res.get("result") or ""


FAKE_SKILL = '''SKILL = {"name": "%(task)s", "task": "%(task)s", "instrument": "TEM",
         "description": "placeholder written by FakeLLM (v1 has no skills)", "parameters": {"quality": %(q).2f}}


def run(microscope, quality=%(q).2f):
    return {"placeholder": True, "quality": quality}
'''


class FakeLLM:
    """Answers with a placeholder skill whose hidden `quality` grows with the iterations; once in a while it
    breaks a rule, to exercise the static check."""

    def __init__(self, seed: int = 0, latency: float = 2.5):
        self.rng, self.latency, self.calls = random.Random(seed), latency, {}

    def ask(self, system: str, content: list) -> str:
        bus.status("llm", "busy", "fake")
        time.sleep(self.latency * self.rng.uniform(0.6, 1.4))
        task = content[0]["text"].split("# Task: ")[1].split("\n")[0]
        self.calls[task] = self.n = self.calls.get(task, 0) + 1
        q = min(1.0, 0.15 + 0.22 * self.n + self.rng.uniform(-0.1, 0.1))
        code = FAKE_SKILL % {"task": task, "q": q}
        if self.rng.random() < 0.2:
            code = code.replace("def run", "import requests\n\n\ndef run")
        n_in = len(content[0]["text"]) // 4
        bus.emit("llm", "orchestrator", "answer", model="fake", stop_reason="end_turn", input_tokens=n_in,
                 output_tokens=1500, cache_read_input_tokens=3000 if self.n > 1 else 0,
                 cache_creation_input_tokens=0 if self.n > 1 else 3000, seconds=round(self.latency, 1))
        bus.status("llm", "idle")
        return ("<analysis>fake iteration %d</analysis>\n<code>```python\n%s```</code>\n"
                "<lesson scope=\"task\">fake lesson %d</lesson>" % (self.n, code, self.n))
