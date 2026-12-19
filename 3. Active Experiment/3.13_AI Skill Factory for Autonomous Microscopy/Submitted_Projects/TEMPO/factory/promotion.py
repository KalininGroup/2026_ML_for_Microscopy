"""Deterministic candidate promotion and regression rules. No model output ever enters these functions."""
from __future__ import annotations

from .config import Budget


def eligible(summary: dict, budget: Budget) -> tuple[bool, str]:
    if summary["n"] == 0 or summary["clean_rate"] is None:
        return False, "no runs recorded"
    if summary["clean_rate"] < budget.min_clean_rate:
        return False, f"clean-pass rate {summary['clean_rate']:.3f} < required {budget.min_clean_rate:.3f}"
    return True, "eligible"


def promote(incumbent: dict | None, cand: dict, budget: Budget) -> tuple[bool, str]:
    """Promote iff eligible AND (no incumbent, or strictly more clean passes, or a meaningfully higher score without losing clean passes)."""
    ok, why = eligible(cand, budget)
    if not ok:
        return False, why
    if incumbent is None:
        return True, "first eligible candidate"
    if cand["clean_rate"] > incumbent["clean_rate"]:
        return True, f"clean rate {incumbent['clean_rate']:.3f} -> {cand['clean_rate']:.3f}"
    if cand["clean_rate"] >= incumbent["clean_rate"] and cand["score"] >= incumbent["score"] + budget.min_improvement:
        return True, f"score {incumbent['score']:.4f} -> {cand['score']:.4f}"
    return False, "no meaningful improvement over incumbent"


def regression_ok(baseline: dict, cand: dict, tol: float = 0.01) -> tuple[bool, str]:
    """Candidate must not lose clean passes versus the baseline on the SAME regression seeds and not lose more than ``tol`` score."""
    if cand["clean_passes"] < baseline["clean_passes"]:
        return False, f"clean passes {baseline['clean_passes']} -> {cand['clean_passes']}"
    if cand["score"] < baseline["score"] - tol:
        return False, f"score {baseline['score']:.4f} -> {cand['score']:.4f} (tolerance {tol})"
    return True, "no regression"
