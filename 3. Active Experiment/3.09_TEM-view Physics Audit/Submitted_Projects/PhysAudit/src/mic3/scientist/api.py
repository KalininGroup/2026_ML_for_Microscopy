"""Opt-in Anthropic Messages client. No automatic retries or ambient agent tools."""
import json
import os
from pathlib import Path
import urllib.error
import urllib.request
from uuid import uuid4

# USD per million tokens, standard API, global routing. Account in microdollars.
RATES = {"claude-sonnet-5-5": (2, 10), "claude-opus-5-5": (4, 20), "claude-fable-5-2": (8, 40)}
LEDGER = Path("runs/scientist-spend.json")
LIMIT = 40_000_000
MAX_OUTPUT = 4096


def key(name="CLAUDE_API_KEY"):
    if os.getenv(name):
        return os.environ[name]
    if Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            field, _, value = line.partition("=")
            if field.strip() == name and value.strip():
                return value.strip().strip('"').strip("'")
    raise RuntimeError(f"Set {name} for this run")


def charge(ticket, amount, path=LEDGER, limit=LIMIT):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = json.loads(path.read_text()) if path.exists() else {}
        new = ticket not in entries
        entries[ticket] = amount
        if new and sum(entries.values()) > limit:
            raise RuntimeError(f"Shared ${limit/1e6:g} local spending limit would be exceeded")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(entries, indent=2))
        temp.replace(path)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def ask(model, prompt, max_output=MAX_OUTPUT):
    rate_in, rate_out = RATES[model]
    body = json.dumps({"model": model, "max_tokens": max_output,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    ticket = uuid4().hex
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body,
                                 headers={"anthropic-version": "2023-06-01", "x-api-key": key(),
                                          "content-type": "application/json"})
    # Conservative UTF-8 byte ceiling plus framing. A timeout retains the full reserve.
    charge(ticket, (len(body) + 2048) * rate_in + max_output * rate_out)
    try:
        opener = urllib.request.build_opener(NoRedirect)
        with opener.open(req, timeout=300) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as error:
        if error.code in (400, 401, 403, 404, 429):
            charge(ticket, 0)
        raise RuntimeError(f"Anthropic HTTP {error.code}, request {error.headers.get('request-id')}") from None
    usage = data["usage"]
    cost = usage["input_tokens"] * rate_in + usage["output_tokens"] * rate_out
    charge(ticket, cost)
    return dict(model=data["model"], message_id=data["id"], usage=usage, micro_usd=cost,
                stop=data["stop_reason"], text="".join(b["text"] for b in data["content"] if b["type"] == "text"))
