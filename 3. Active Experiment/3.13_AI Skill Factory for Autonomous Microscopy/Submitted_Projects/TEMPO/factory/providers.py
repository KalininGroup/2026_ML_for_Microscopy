"""Model-provider abstraction. The factory only ever sees ``ModelProvider.complete``.

AnthropicProvider  - live Messages API call (stdlib urllib only; key from env / .env; never logged)
ReplayProvider     - serves genuinely recorded model replies from experiments/ (no network, cost 0 new)
ScriptedProvider   - canned replies for SYNTHETIC tests only (clearly labelled in every record)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict

from . import config
from .budget import BudgetExceeded, CostLedger, estimate_usd


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    estimated_usd: float | None          # ESTIMATE = measured tokens x configured price
    stop_reason: str | None = None
    evidence_kind: str = "live"          # live | replayed | synthetic
    latency_s: float | None = None
    request_id: str | None = None

    def to_dict(self):
        return asdict(self)


class ModelProvider(ABC):
    name = "abstract"
    model = "unknown"

    @abstractmethod
    def complete(self, prompt: str, *, max_tokens: int = 2400, purpose: str = "generate", key: str | None = None) -> Completion: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # never follow redirects with credentials attached
        return None


class AnthropicProvider(ModelProvider):
    name = "anthropic"

    def __init__(self, model: str = config.DEFAULT_MODEL, ledger: CostLedger | None = None, timeout: float = 90.0,
                 effort: str | None = None, max_retries: int = 2):
        config.load_dotenv()
        self.model, self.ledger, self.timeout, self.max_retries = model, ledger, timeout, max_retries
        self.effort = os.environ.get("FACTORY_EFFORT", "low" if effort is None else effort) or None
        self._key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self._key.startswith("sk-ant-"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env, see .env.example). Offline modes need no key.")

    def complete(self, prompt, *, max_tokens=2400, purpose="generate", key=None) -> Completion:
        worst = estimate_usd(len(prompt) // 3 + 1, max_tokens)
        uid = self.ledger.reserve(worst, purpose, self.model) if self.ledger else None
        body = dict(model=self.model, max_tokens=max_tokens, messages=[dict(role="user", content=prompt)])
        if self.effort:
            body["output_config"] = dict(effort=self.effort)  # mirrors the recorded historical requests
        req = urllib.request.Request(config.API_URL, data=json.dumps(body).encode(), method="POST", headers={
            "x-api-key": self._key, "anthropic-version": config.API_VERSION, "content-type": "application/json"})
        opener = urllib.request.build_opener(_NoRedirect)
        t0, last = time.time(), None
        for attempt in range(self.max_retries + 1):
            try:
                with opener.open(req, timeout=self.timeout) as r:
                    res = json.load(r)
                break
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code in (429, 500, 502, 503, 529) and attempt < self.max_retries:
                    time.sleep(2 ** attempt * 2)
                    continue
                if self.ledger and uid:
                    self.ledger.void(uid) if e.code in (400, 401, 403, 404, 413, 429) else None
                raise RuntimeError(f"Anthropic request failed: {last}") from None
            except Exception as e:  # network error: keep the reservation (call may have been billed)
                raise RuntimeError(f"Anthropic request unconfirmed ({type(e).__name__}); budget reservation kept") from None
        u = res.get("usage", {})
        i, o = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        usd = estimate_usd(i, o)
        if self.ledger and uid:
            self.ledger.settle(uid, i, o, usd)
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text").strip()
        return Completion(text, res.get("model", self.model), i, o, usd, res.get("stop_reason"), "live", time.time() - t0, res.get("id"))


class ReplayProvider(ModelProvider):
    """Serves recorded replies by key; raises if a key is missing (never invents a reply)."""
    name = "replay"

    def __init__(self, records: dict[str, dict], model: str = config.DEFAULT_MODEL):
        self.records, self.model = records, model

    def complete(self, prompt, *, max_tokens=2400, purpose="generate", key=None) -> Completion:
        if key is None or key not in self.records:
            raise KeyError(f"no recorded reply for key {key!r}")
        r = self.records[key]
        return Completion(r["text"], r.get("model", self.model), r.get("input_tokens"), r.get("output_tokens"),
                          r.get("estimated_usd"), r.get("stop_reason"), "replayed", None, r.get("request_id"))


class ScriptedProvider(ModelProvider):
    """SYNTHETIC: returns canned replies in order. Used only by tests; records are tagged evidence_kind='synthetic'."""
    name = "scripted-synthetic"

    def __init__(self, replies: list[str], model: str = "synthetic-test-model"):
        self.replies, self.model, self.calls = list(replies), model, 0

    def complete(self, prompt, *, max_tokens=2400, purpose="generate", key=None) -> Completion:
        if not self.replies:
            raise RuntimeError("scripted provider exhausted")
        self.calls += 1
        text = self.replies.pop(0)
        i, o = len(prompt) // 4, len(text) // 4
        return Completion(text, self.model, i, o, estimate_usd(i, o), "end_turn", "synthetic")
