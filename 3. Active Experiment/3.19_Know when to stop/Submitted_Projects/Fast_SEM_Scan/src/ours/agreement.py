"""The seed-agreement stop rule (E12, post hoc; logs/e12_choices_before_run.md). One copy,
used by scripts/e12_seed_agreement_rule.py and by the one-field tool ours.measure.

Three trainings of the field's fold (seeds 0, 1, 2) each read the field.
1. Fast BSE (bse_low): estimate = mean of the three fractions. Accept if their range
   (max - min, in pp) is at most tau; otherwise request bse_high.
2. After bse_high: per seed, the fused bse_low+bse_high fraction exactly as in the "always slow
   BSE (fused)" control (ours.fuse.fuse_views, bse_low as reference). Estimate = mean of the
   three fused fractions. Accept if their range is at most tau; otherwise abstain.
Same tau at both steps; "at most" includes tau itself. Nothing is fitted. NAMED_TAU = 2.5 pp is
the value the README reports; it was named after the per-field errors had been seen, so the
sweep 1.0-4.0 pp in results/e12_seed_agreement_rule/ is the main result.

numpy and OpenCV only (through ours.fuse); this module never imports torch.
"""

from __future__ import annotations

from . import fuse

SEEDS = (0, 1, 2)
FAST, SLOW, FUSED = "bse_low", "bse_high", "bse_low+bse_high"
NAMED_TAU = 2.5


def mean3(values) -> float:
    """Mean of the seed values, summed left to right (as a plain pandas row mean)."""
    values = [float(v) for v in values]
    return sum(values) / len(values)


def range_pp(values) -> float:
    values = [float(v) for v in values]
    return (max(values) - min(values)) * 100


def decide(fast, fused, tau: float) -> dict:
    """E12 decision for one field. fast: the seeds' fast-scan fractions; fused: the seeds' fused
    fractions, or None if no slow image of the same field exists. Accept when the range <= tau."""
    r1, e1 = range_pp(fast), mean3(fast)
    if r1 <= tau:
        return {"decision": "accept_fast", "stage": 1, "accepted": True, "slow_scan": False,
                "fast_range_pp": r1, "fast_estimate": e1, "fused_range_pp": None, "fused_estimate": None,
                "final_estimate": e1}
    if fused is None:
        return {"decision": "abstain_no_slow_image", "stage": 1, "accepted": False, "slow_scan": False,
                "fast_range_pp": r1, "fast_estimate": e1, "fused_range_pp": None, "fused_estimate": None,
                "final_estimate": e1}
    r2, e2 = range_pp(fused), mean3(fused)
    ok = r2 <= tau
    return {"decision": "accept_slow" if ok else "abstain", "stage": 2, "accepted": ok, "slow_scan": True,
            "fast_range_pp": r1, "fast_estimate": e1, "fused_range_pp": r2, "fused_estimate": e2,
            "final_estimate": e2}


def charged(cost_fast: float, cost_slow: float, slow_scan: bool) -> float:
    """An upgraded field pays both views, whether it is then accepted or abstained."""
    return cost_fast + (cost_slow if slow_scan else 0.0)


def fast_fraction(fast_map) -> tuple[float, str]:
    """One seed's fast-scan fraction, as E3 computes the bse_low estimate (one view: mean(p > 0.5))."""
    f = fuse.fuse_views({FAST: fast_map}, fuse.REFERENCE, fuse.THRESHOLD)
    return f.fraction, f.mode


def fused_fraction(fast_map, slow_map) -> tuple[float, str]:
    """The control's fusion of one seed's fast and slow maps (bse_low is the reference)."""
    f = fuse.fuse_views({FAST: fast_map, SLOW: slow_map}, fuse.REFERENCE, fuse.THRESHOLD)
    return f.fraction, f.mode
