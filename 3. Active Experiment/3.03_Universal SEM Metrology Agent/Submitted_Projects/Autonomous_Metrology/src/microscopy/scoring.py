"""The real scoring rules, so the harness and the orchestrator optimise the right thing.

From each challenge's `scoring` block (docs/challenges.json):
    score = base * q * exp(-t / t_ref) * exp(-charge / dose_ref) - alarm_penalty * alarms - attempt_penalty * (attempt - 1)
    never below 0; q in [0.5, 1]: 1 = exact, 0.5 = at the tolerance (we assume linear in between).
With attempts = 1 a wrong answer scores 0 (as does no answer), so:
    expected score = P(correct) * E[score | correct]
"""

from __future__ import annotations

import math

from microscopy import challenges


def params(challenge_id: str) -> dict:
    return challenges.snapshot()[challenge_id]["scoring"]


def quality(rel_err: float, tolerance: float) -> float:
    """q: 1 at zero error, 0.5 at the tolerance, 0 (wrong) beyond it. Linear: an assumption, not documented."""
    e = abs(rel_err)
    if not math.isfinite(e) or e > tolerance:
        return 0.0
    return 1.0 - 0.5 * e / tolerance


def score(challenge_id: str, q: float, t_s: float, alarms: int = 0, charge_C: float = 0.0, attempt: int = 1) -> float:
    """Score of an ACCEPTED answer (q > 0). Wrong answers score 0."""
    if q <= 0:
        return 0.0
    p = params(challenge_id)
    s = p["base"] * q * math.exp(-t_s / p["t_ref"])
    if p.get("dose_ref"):
        s *= math.exp(-charge_C / p["dose_ref"])
    s -= p["alarm_penalty"] * alarms + p["attempt_penalty"] * (attempt - 1)
    return max(s, 0.0)


def expected_score(challenge_id: str, p_correct: float, q_if_correct: float, t_s: float, alarms: int = 0) -> float:
    return max(min(p_correct, 1.0), 0.0) * score(challenge_id, q_if_correct, t_s, alarms)


def marginal_value_of_waiting(challenge_id: str, t_s: float, dt_s: float, p_now: float, p_later: float,
                              q: float = 0.8) -> float:
    """Expected-score gain from refining for dt more seconds (orchestrator / agent stop rule).

    Positive -> keep refining; negative -> submit now. Every 10 s costs ~2 % at t_ref = 500 s.
    """
    return expected_score(challenge_id, p_later, q, t_s + dt_s) - expected_score(challenge_id, p_now, q, t_s)
