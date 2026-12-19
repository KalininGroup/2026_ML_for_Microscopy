"""One-field follow-up. Fit thresholds on other specimens, then replay only paid images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scale_sentinel import prediction, uncertainty
from scale_workflow import BSE, PIXELS, SE, Measurement

if TYPE_CHECKING:
    from reliable_sem.core import Replay
    from scale_workflow import Predictor

Row = dict[str, Any]


def reason(fine_pct: float, coarse_pct: float, rule: Row) -> str:
    """Explain a request using only readings of the first image."""
    if not rule["lower_pct"] <= fine_pct <= rule["upper_pct"]:
        return "outside training range"
    if abs(fine_pct - coarse_pct) > rule["gap_pp"]:
        return "grid disagreement"
    return "no alarm"


def measure(
    stream: Replay,
    predict: Predictor,
    calibration: Row,
    *,
    use_range: bool = True,
    limit_pp: float | None = None,
    check_before_purchase: bool = False,
) -> Measurement:
    """Measure, optionally buy SE, and optionally withhold on estimated uncertainty.

    Args:
        stream: Fresh replay for one registered field.
        predict: Foreground probabilities for a paid crop at a specified grid.
        calibration: Reciprocal training estimates and choices for this fold.
        use_range: Use the rule with the training-range check or its ablation.
        limit_pp: Refuse if the largest relevant calibration error exceeds this
            tolerance. With None, issue every affordable decision.
        check_before_purchase: Skip SE when its preselected reader already fails the
            refusal test. Applies only to a cutoff fixed before the second image.

    Returns:
        One consistent mask and fraction, or two nulls and an itemised invoice.
    """
    if stream.requested or stream.cost:
        raise ValueError("Use a fresh replay")
    if check_before_purchase and limit_pp is None:
        raise ValueError("Early refusal requires a reporting cutoff")
    rule = calibration["range" if use_range else "gap"]
    image = stream.request(BSE).image
    probability = prediction(predict, image, 512)
    low = probability >= 0.5
    fine = 100 * float(low.mean())
    coarse = 100 * float((prediction(predict, image, 256) >= 0.5).mean())
    why = reason(fine, coarse, rule)
    need = why != "no alarm"
    can_pay = SE in stream.available and (
        stream.cost + stream.available[SE] * 1e6 * PIXELS <= stream.budget + 1e-8
    )
    # This uncertainty radius depends on the training pair and reader alone. It
    # cannot shrink after seeing SE, even if the second image is perfectly clear.
    skip = (
        need
        and can_pay
        and check_before_purchase
        and limit_pp is not None
        and calibration["errors"][rule["paid"]]["max_pp"] > limit_pp
    )
    bought = need and can_pay and not skip
    steps: list[Row] = [
        {
            "view": BSE,
            "reader": "low",
            "fine_pct": fine,
            "coarse_pct": coarse,
            "gap_pp": abs(fine - coarse),
            "reason": why,
            "cumulative_us_per_pixel": float(stream.cost) / PIXELS,
            "donor_errors": uncertainty(fine, "low", calibration),
            "action": "request SE" if bought else "issue",
        }
    ]
    mask = low
    if bought:
        extra = prediction(predict, stream.request(SE).image, 512)
        reader = rule["paid"]
        if reader == "both":
            extra = (probability.astype(np.float64) + extra) / 2
        mask = extra >= 0.5
        percent = 100 * float(mask.mean())
        steps.append(
            {
                "view": SE,
                "reader": reader,
                "fine_pct": percent,
                "coarse_pct": None,
                "gap_pp": None,
                "reason": "two-detector mean" if reader == "both" else "SE replaces BSE",
                "cumulative_us_per_pixel": float(stream.cost) / PIXELS,
                "donor_errors": uncertainty(percent, reader, calibration),
                "action": "issue",
            }
        )
    terminal = steps[-1]
    if skip:
        terminal["action"] = "withhold, second reader would exceed cutoff"
        terminal["proposed_reader"] = rule["paid"]
        terminal["proposed_radius_pp"] = calibration["errors"][rule["paid"]]["max_pp"]
    elif need and not bought:
        terminal["action"] = "withhold, SE unavailable or over budget"
    elif limit_pp is not None and terminal["donor_errors"]["max_error_pp"] > limit_pp:
        terminal["action"] = "withhold, donor error above tolerance"
    issued = terminal["action"] == "issue"
    audit = {
        "rule": "trained" if limit_pp is None else "trained-selective",
        "thresholds": rule,
        "reason": why,
        "final_reason": terminal["reason"],
        "initial512": int(low.sum()) * 4,
        "final512": int(mask.sum()) * 4,
        "purchased": int(bought),
        "issued": int(issued),
        "blocked": int(need and not can_pay),
        "passes": 6 + 3 * int(bought),
        "steps": steps,
        "requests": list(stream.requested),
        "cost_proxy": float(stream.cost),
        "dwell_us_per_pixel": float(stream.cost) / PIXELS,
    }
    if check_before_purchase:
        audit["rule"] = "trained-early"
        audit["skipped"] = int(skip)
    if not issued:
        return Measurement(None, None, audit)
    return Measurement(float(mask.mean()), mask.repeat(2, 0).repeat(2, 1), audit)
