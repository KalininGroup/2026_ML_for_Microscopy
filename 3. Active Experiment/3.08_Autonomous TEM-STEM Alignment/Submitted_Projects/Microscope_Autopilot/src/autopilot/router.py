"""Router client: every model call goes through here and lands in the ledger.

Talks to an OpenAI-compatible endpoint (Fireworks). The requested model comes from the
role; the served model is read back from the response and logged, which is the evidence
for "which model did which step".
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from . import config
from .ledger import Ledger


@dataclass
class RouteResult:
    text: str
    requested_model: str
    served_model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float | None


def _cost(prices: dict, model: str, p: int, c: int) -> float | None:
    # served ids may arrive as "accounts/fireworks/models/<id>" or bare "<id>"; prices.toml uses bare ids
    for key in (model, model.rsplit("/", 1)[-1]):
        price = prices.get(key)
        if price:
            return round(p / 1e6 * price["input"] + c / 1e6 * price["output"], 8)
    return None


class Router:
    def __init__(
        self,
        ledger: Ledger,
        roles: dict[str, config.Role] | None = None,
        client: Any = None,
        prices: dict | None = None,
        run_id: str | None = None,
    ):
        self.ledger = ledger
        self.roles = roles if roles is not None else config.load_roles()
        self.prices = prices if prices is not None else config.load_prices()
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI  # imported lazily so tests need no SDK or key

            self._client = OpenAI(base_url=config.base_url(), api_key=config.api_key())
        return self._client

    def call(
        self,
        role: str,
        messages: list[dict],
        *,
        board: str | None = None,
        seed: int | None = None,
        label: str | None = None,
        model: str | None = None,
        **overrides: Any,
    ) -> RouteResult:
        """One chat completion. `model` overrides the role's model (used by bake-offs)."""
        spec = self.roles[role]
        requested = model or spec.model
        kwargs: dict[str, Any] = {"model": requested, "messages": messages, "max_tokens": spec.max_tokens}
        if spec.temperature is not None:
            kwargs["temperature"] = spec.temperature
        if spec.extra:
            kwargs["extra_body"] = dict(spec.extra)
        kwargs.update(overrides)

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        usage = getattr(resp, "usage", None)
        p = int(getattr(usage, "prompt_tokens", 0) or 0)
        c = int(getattr(usage, "completion_tokens", 0) or 0)
        served = getattr(resp, "model", None) or requested
        text = resp.choices[0].message.content or ""
        cost = _cost(self.prices, served, p, c)

        self.ledger.record(
            run_id=self.run_id, board=board, seed=seed, kind=spec.kind, role=role,
            requested_model=requested, served_model=served,
            prompt_tokens=p, completion_tokens=c, latency_ms=latency_ms, cost_usd=cost,
            command=label or role,
        )
        return RouteResult(text, requested, served, p, c, latency_ms, cost)
