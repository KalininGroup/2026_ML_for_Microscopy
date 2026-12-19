"""Calls to Claude through the Anthropic API, with a cost ledger and a hard spending cap.

Used by m1_agent.py, n2_sealed_agent.py and m2_llm_judge.py. Needs `pip install anthropic` and ANTHROPIC_API_KEY set in your
shell. Every response's usage is added to a ledger file, and a call is refused before it is made if it could take the total past
the cap. Prices are USD per million tokens from https://platform.claude.com/docs/en/about-claude/pricing, read on 17 Dec 2026.
"""
import json
import time
from pathlib import Path

PRICES = {
    "claude-sonnet-5-5": dict(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    "claude-haiku-5-5": dict(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
    "claude-opus-5-5": dict(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
}


class OverCap(Exception):
    pass


class Ledger:
    """Tokens and dollars per call, kept in a JSON file so a stopped run can be resumed without forgetting what it spent."""

    def __init__(self, path, cap):
        self.path, self.cap = Path(path), float(cap)
        self.rows = json.loads(self.path.read_text())["calls"] if self.path.exists() else []

    @property
    def spent(self):
        return sum(r["usd"] for r in self.rows)

    def cost(self, model, u):
        p = PRICES[model]
        return (u.get("input_tokens", 0) * p["input"] + u.get("output_tokens", 0) * p["output"]
                + (u.get("cache_creation_input_tokens") or 0) * p["cache_write"] + (u.get("cache_read_input_tokens") or 0) * p["cache_read"]) / 1e6

    def add(self, model, usage, label):
        u = {k: getattr(usage, k, None) for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        usd = self.cost(model, u)
        self.rows.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), label=label, model=model, **u, usd=round(usd, 6)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(dict(cap_usd=self.cap, spent_usd=round(self.spent, 4), calls=self.rows), indent=1))
        return usd

    def check(self, model, prompt_tokens, max_tokens):
        """Refuse a call that could pass the cap, pricing the whole prompt as if nothing were cached."""
        p = PRICES[model]
        worst = (prompt_tokens * p["cache_write"] + max_tokens * p["output"]) / 1e6
        if self.spent + worst > self.cap:
            raise OverCap(f"stopping: ${self.spent:.2f} spent, the next call could cost up to ${worst:.2f}, the cap is ${self.cap:.2f}")


def rough_tokens(obj):
    """A deliberately generous token count (one per three characters) for the cap check."""
    return len(json.dumps(obj, default=str)) // 3 + 1


def create(client, ledger, label, **kw):
    """client.messages.create with the cap checked first, retries on overload, and the usage written to the ledger."""
    ledger.check(kw["model"], rough_tokens([kw.get("system"), kw.get("tools"), kw["messages"]]), kw["max_tokens"])
    for attempt in range(6):
        try:
            r = client.messages.create(**kw)
            ledger.add(kw["model"], r.usage, label)
            return r
        except Exception as e:  # overloaded or rate-limited: wait and retry; anything else is raised
            status = getattr(e, "status_code", None)
            if status in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep(5 * 2 ** attempt)
                continue
            raise


def cache_last(messages):
    """Mark the end of the conversation so far for prompt caching; later turns then re-read it at a tenth of the price."""
    for m in messages:
        if isinstance(m["content"], list):
            for b in m["content"]:
                b.pop("cache_control", None)
    last = messages[-1]
    if isinstance(last["content"], str):
        last["content"] = [dict(type="text", text=last["content"])]
    last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return messages


def plain(content):
    """Response content blocks as plain dicts, for transcripts and for sending back."""
    out = []
    for b in content:
        d = b.model_dump() if hasattr(b, "model_dump") else dict(b)
        out.append({k: v for k, v in d.items() if v is not None and k != "citations"})
    return out
