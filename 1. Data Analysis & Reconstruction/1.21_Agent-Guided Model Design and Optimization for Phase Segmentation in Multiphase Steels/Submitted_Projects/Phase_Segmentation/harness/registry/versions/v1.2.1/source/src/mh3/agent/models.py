"""Which LLM does which job (B2: one for all; B3: chosen per role), and what every call cost.

Roles are the same in both tracks, so B2 vs B3 differ only in model allocation (proposal, section 05).
B3's choice uses the task (role defaults), failure history (escalate after a failed call) and resource use
(cheaper models where the role is routine); every choice is logged with its reason (R8).
"""

import time

from langchain_core.callbacks import BaseCallbackHandler

ROLES = ("main", "researcher", "critic", "analyst")

# USD per million tokens (input, output). Source: Claude API model table, Nov 2026.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
LADDER = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]  # escalation order, cheapest first

B2_MODEL = "claude-opus-5-5"  # decision D3 in docs/t5-agent-design.md (open: team)
B3_DEFAULTS = {  # decision D4 (open: team)
    "main": ("claude-opus-5-5", "plans the try and decides; the hardest reasoning"),
    "researcher": ("claude-sonnet-5-5", "reads passages and copies quotes; much text, moderate reasoning"),
    "critic": ("claude-sonnet-5-5", "checks method only; a different model than the proposer, so it is a second view"),
    "analyst": ("claude-haiku-5-5", "summarises numbers that code already computed; routine"),
}
EFFORT = {"main": "medium", "researcher": "low", "critic": "low", "analyst": "low"}


class Router:
    """B2: same model everywhere. B3: role default, one step up the ladder after each failure of that role."""

    def __init__(self, track: str, b2_model: str = B2_MODEL, role_models: dict | None = None):
        self.track, self.b2_model = track, b2_model
        self.role_models = role_models or {}  # B3 only: the user's per-role choice replaces the default
        self.failures = {r: 0 for r in ROLES}
        self.log: list[dict] = []

    def pick(self, role: str) -> str:
        if self.track != "B3":
            model, why = self.b2_model, "B2: one model for every role"
        else:
            model, why = B3_DEFAULTS[role]
            if self.role_models.get(role):
                model, why = self.role_models[role], "chosen by the user for this role"
            steps = self.failures[role]
            if steps:
                i = min(LADDER.index(model) + steps, len(LADDER) - 1)
                model, why = LADDER[i], f"{why}; escalated {steps} step(s) after failed {role} call(s)"
        self.log.append({"role": role, "model": model, "why": why, "time": time.strftime("%H:%M:%S")})
        return model

    def failed(self, role: str) -> None:
        self.failures[role] += 1

    def succeeded(self, role: str) -> None:
        self.failures[role] = 0  # failure history is per streak, so one bad call doesn't pin the big model


class UsageMeter(BaseCallbackHandler):
    """Counts every chat-model call (main agent and sub-agents alike) with tokens, seconds and cost."""

    def __init__(self):
        self.calls: list[dict] = []
        self._t0: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        self._t0[run_id] = (time.perf_counter(), (metadata or {}).get("mh3_role", "?"),
                            (metadata or {}).get("ls_model_name") or (serialized or {}).get("kwargs", {}).get("model"))

    def on_llm_end(self, response, *, run_id, **kw):
        t0, role, model = self._t0.pop(run_id, (time.perf_counter(), "?", None))
        usage = {}
        try:
            msg = response.generations[0][0].message
            usage = msg.usage_metadata or {}
            model = (msg.response_metadata or {}).get("model_name") or model
        except (AttributeError, IndexError):
            pass
        cache = usage.get("input_token_details") or {}
        row = {"role": role, "model": model, "seconds": round(time.perf_counter() - t0, 2),
               "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0),
               "cache_read": cache.get("cache_read", 0)}
        p_in, p_out = PRICES.get(model, (0.0, 0.0))
        # shortcut: input_tokens already includes cache reads, priced here at the full rate (upper bound)
        row["cost_usd"] = round((row["tokens_in"] * p_in + row["tokens_out"] * p_out) / 1e6, 6)
        self.calls.append(row)

    def on_llm_error(self, error, *, run_id, **kw):
        t0, role, model = self._t0.pop(run_id, (time.perf_counter(), "?", None))
        self.calls.append({"role": role, "model": model, "seconds": round(time.perf_counter() - t0, 2),
                           "error": f"{type(error).__name__}: {error}"[:300]})

    def since(self, start: int) -> dict:
        rows = self.calls[start:]
        return {"calls": len(rows), "errors": sum(1 for r in rows if "error" in r),
                "tokens_in": sum(r.get("tokens_in", 0) for r in rows),
                "tokens_out": sum(r.get("tokens_out", 0) for r in rows),
                "seconds": round(sum(r["seconds"] for r in rows), 1),
                "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rows), 5),
                "models": sorted({r["model"] for r in rows if r.get("model")}),
                "per_call": rows}


def make_model(name: str, role: str, meter: UsageMeter):
    """A ChatAnthropic for one role. Kept tiny so tests can swap in a fake model factory."""
    from langchain_anthropic import ChatAnthropic
    # streaming + summarized thinking: the tracer sees every token and the reasoning summary as it arrives
    return ChatAnthropic(model=name, max_tokens=16000, output_config={"effort": EFFORT[role]}, streaming=True,
                         thinking={"type": "adaptive", "display": "summarized"},
                         callbacks=[meter], metadata={"mh3_role": role})
