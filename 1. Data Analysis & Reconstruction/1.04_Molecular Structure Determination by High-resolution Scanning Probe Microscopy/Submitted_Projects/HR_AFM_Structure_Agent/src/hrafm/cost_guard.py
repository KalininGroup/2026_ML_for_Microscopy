"""Cost guard: estimate before every Claude call, enforce budgets, record real cost.

Design (same spirit as cost_check in reg-checker):
  1. count_tokens on the exact request (free) -> worst-case cost, cold cache assumed
  2. reserve that worst case in a SQLite ledger (per day) -> refuse if the daily cap is hit
  3. refuse if the per-molecule cap would be exceeded
  4. make the call, then settle the reservation with the real cost from `usage`
     (unknown failure -> settle at worst case; definite non-billed failure -> release)

Prices come from config/pricing.json (copy config/pricing.example.json and fill it from
the pricing page in the Claude Console). Missing rates = refuse to run, never "free".
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

PRICING_FILE = Path(os.getenv("HRAFM_PRICING", "config/pricing.json"))
LEDGER_FILE = Path(os.getenv("HRAFM_LEDGER", "results/ledger.db"))
DAILY_CAP = float(os.getenv("HRAFM_DAILY_CAP_USD", "10"))
MOLECULE_CAP = float(os.getenv("HRAFM_MOLECULE_CAP_USD", "0.10"))
RATE_KEYS = ("input", "output", "cache_write_5m", "cache_write_1h", "cache_read")


class BudgetStop(Exception):
    """Raised when a call must not be made. `.reason` is a stop_reason value."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class PricingError(Exception):
    pass


# ---------------------------------------------------------------- pricing
@dataclass
class Rates:  # USD per million tokens
    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float
    min_cache_tokens: int = 1024


def load_pricing(path: Path = PRICING_FILE) -> dict[str, Rates]:
    if not path.exists():
        raise PricingError(f"{path} missing: copy config/pricing.example.json and fill in the rates "
                           "from the Claude Console pricing page.")
    cfg = json.loads(path.read_text())
    out = {}
    for model, r in cfg.get("models", {}).items():
        missing = [k for k in RATE_KEYS if not isinstance(r.get(k), (int, float))]
        if missing:
            raise PricingError(f"{model}: missing rates {missing} in {path}. Refusing to run.")
        out[model] = Rates(**{k: float(r[k]) for k in RATE_KEYS},
                           min_cache_tokens=int(r.get("min_cache_tokens", 1024)))
    if not out:
        raise PricingError(f"no models in {path}")
    return out


def _u(usage) -> dict:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    return usage.model_dump() if hasattr(usage, "model_dump") else dict(vars(usage))


def actual_cost(usage, r: Rates) -> float:
    """Exact cost of one response. Cache writes billed per TTL; falls back to the aggregate."""
    u = _u(usage)
    cc = u.get("cache_creation") or {}
    if cc:
        w5 = cc.get("ephemeral_5m_input_tokens", 0) or 0
        w1 = cc.get("ephemeral_1h_input_tokens", 0) or 0
    else:
        w5, w1 = u.get("cache_creation_input_tokens", 0) or 0, 0
    return ((u.get("input_tokens", 0) or 0) * r.input
            + (u.get("output_tokens", 0) or 0) * r.output
            + w5 * r.cache_write_5m + w1 * r.cache_write_1h
            + (u.get("cache_read_input_tokens", 0) or 0) * r.cache_read) / 1e6


def worst_case(total_in: int, cacheable: int, max_tokens: int, r: Rates, ttl: str = "5m") -> float:
    """Cold cache: the cacheable prefix is written (1.25x or 2x), the rest is plain input."""
    write = r.cache_write_1h if ttl == "1h" else r.cache_write_5m
    cacheable = min(cacheable, total_in)
    return (cacheable * write + (total_in - cacheable) * r.input + max_tokens * r.output) / 1e6


def scenarios(total_in: int, cacheable: int, max_tokens: int, max_rounds: int, r: Rates) -> dict:
    """Optimistic / expected / worst cost for ONE molecule (rounds grow the context ~linearly)."""
    def warm(ti):
        c = min(cacheable, ti)
        return (c * r.cache_read + (ti - c) * r.input) / 1e6
    opt = warm(total_in) + 0.25 * max_tokens * r.output / 1e6
    exp = (worst_case(total_in, cacheable, int(0.6 * max_tokens), r)
           + warm(total_in + int(0.6 * max_tokens)) + 0.6 * max_tokens * r.output / 1e6)
    worst = sum(worst_case(total_in + k * max_tokens, cacheable, max_tokens, r) for k in range(max_rounds))
    return {"optimistic": opt, "expected": exp, "worst": worst}


# ---------------------------------------------------------------- ledger
def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class Ledger:
    def __init__(self, path: Path = LEDGER_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS spend(
            id INTEGER PRIMARY KEY, ts TEXT, day TEXT, item TEXT, model TEXT,
            reserved REAL, actual REAL, status TEXT)""")

    def used_today(self) -> float:
        return self.db.execute(
            "SELECT COALESCE(SUM(COALESCE(actual, reserved)),0) FROM spend "
            "WHERE day=? AND status!='released'", (utc_day(),)).fetchone()[0]

    def reserve(self, item: str, model: str, est: float, daily_cap: float) -> int | None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.used_today() + est > daily_cap:
                self.db.execute("ROLLBACK")
                return None
            cur = self.db.execute(
                "INSERT INTO spend(ts,day,item,model,reserved,status) VALUES(?,?,?,?,?,'reserved')",
                (datetime.now(timezone.utc).isoformat(), utc_day(), item, model, est))
            self.db.execute("COMMIT")
            return cur.lastrowid
        except Exception:
            self.db.execute("ROLLBACK")
            raise

    def settle(self, rid: int, actual: float) -> None:
        self.db.execute("UPDATE spend SET actual=?, status='settled' WHERE id=?", (actual, rid))

    def release(self, rid: int) -> None:
        self.db.execute("UPDATE spend SET status='released' WHERE id=?", (rid,))


# ---------------------------------------------------------------- per molecule
@dataclass
class Tracker:
    item: str
    cap_usd: float = field(default_factory=lambda: float(os.getenv("HRAFM_MOLECULE_CAP_USD", "0.10")))
    spend_usd: float = 0.0
    rounds: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    errors: int = 0
    stop_reason: str = ""
    warnings: list = field(default_factory=list)

    def row(self) -> dict:
        d = asdict(self)
        total_in = self.input_tokens + self.cache_read + self.cache_write
        d["cache_hit_ratio"] = round(self.cache_read / total_in, 3) if total_in else 0.0
        d["spend_usd"] = round(self.spend_usd, 5)
        return d


# ---------------------------------------------------------------- the guard
class Guard:
    def __init__(self, client, daily_cap: float = DAILY_CAP, dry_run: bool = False,
                 max_retries: int = 2):
        self.client, self.daily_cap, self.dry_run, self.max_retries = client, daily_cap, dry_run, max_retries
        self.pricing = load_pricing()
        self.ledger = Ledger()
        self.consecutive_errors = 0

    def rates(self, model: str) -> Rates:
        if model not in self.pricing:
            raise PricingError(f"no rates for {model} in {PRICING_FILE}")
        return self.pricing[model]

    def create(self, tracker: Tracker, **kw):
        """Drop-in for client.messages.create with budget checks. Raises BudgetStop."""
        model, max_tokens = kw["model"], kw.get("max_tokens", 1024)
        r = self.rates(model)
        count_kw = {k: v for k, v in kw.items() if k in ("model", "system", "tools", "messages", "tool_choice")}
        total_in = self.client.messages.count_tokens(**count_kw).input_tokens
        cacheable = _cacheable_tokens(kw, total_in)
        if 0 < cacheable < r.min_cache_tokens:
            tracker.warnings.append(f"cache prefix ~{cacheable} tok < min {r.min_cache_tokens}: not cached")
        est = worst_case(total_in, cacheable, max_tokens, r)
        self.last_estimate = {"model": model, "input_tokens": total_in, "cacheable": cacheable,
                              "max_tokens": max_tokens, "next_call_worst": est}
        if tracker.spend_usd + est > tracker.cap_usd:
            raise BudgetStop("molecule_budget_reached",
                             f"spent {tracker.spend_usd:.4f} + next {est:.4f} > cap {tracker.cap_usd}")
        if self.dry_run:
            raise BudgetStop("dry_run", f"next call worst case ${est:.4f} ({total_in} input tokens)")
        rid = self.ledger.reserve(tracker.item, model, est, self.daily_cap)
        if rid is None:
            raise BudgetStop("daily_budget_reached", f"used ${self.ledger.used_today():.2f} of {self.daily_cap}")

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.messages.create(**kw)
                break
            except Exception as e:  # noqa: BLE001
                status = getattr(e, "status_code", None)
                tracker.errors += 1
                self.consecutive_errors += 1
                if self.consecutive_errors >= 5:
                    self.ledger.settle(rid, est)
                    raise BudgetStop("error", f"5 consecutive API errors, last: {e}") from e
                if status in (400, 401, 403, 404, 413, 429, 529) and attempt < self.max_retries:
                    continue  # not billed: retry under the same reservation
                if status in (400, 401, 403, 404, 413):
                    self.ledger.release(rid)  # rejected before any work: not billed
                else:
                    self.ledger.settle(rid, est)  # unknown: assume worst case
                raise BudgetStop("error", str(e)) from e
        self.consecutive_errors = 0

        if getattr(resp, "model", model) and not str(getattr(resp, "model", model)).startswith(model):
            tracker.warnings.append(f"response model {resp.model} != requested {model}; check pricing")
        u = _u(resp.usage)
        cost = actual_cost(u, r)
        self.ledger.settle(rid, cost)
        tracker.spend_usd += cost
        tracker.rounds += 1
        tracker.input_tokens += u.get("input_tokens", 0) or 0
        tracker.output_tokens += u.get("output_tokens", 0) or 0
        tracker.cache_read += u.get("cache_read_input_tokens", 0) or 0
        tracker.cache_write += u.get("cache_creation_input_tokens", 0) or 0
        if tracker.rounds >= 2 and not u.get("cache_read_input_tokens") and u.get("cache_creation_input_tokens"):
            tracker.warnings.append(f"round {tracker.rounds}: cache miss (prefix changed?)")
        return resp


def _cacheable_tokens(kw: dict, total_in: int) -> int:
    """Rough size of the cached prefix: system + tools, estimated at ~4 chars per token."""
    if not _has_cache_control(kw):
        return 0
    chars = len(json.dumps(kw.get("system", ""))) + len(json.dumps(kw.get("tools", [])))
    return min(total_in, chars // 4)


def _has_cache_control(kw: dict) -> bool:
    return "cache_control" in json.dumps({k: kw.get(k) for k in ("system", "tools")}, default=str)
