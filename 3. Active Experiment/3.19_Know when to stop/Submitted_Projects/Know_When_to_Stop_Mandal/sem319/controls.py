"""The standalone DINOv3 and DINOv2 comparators at the same per-field cap."""

from .dataset import LONG, QUICK, SE
from .policy import Result
from .readouts import EPS, TOL, envelope


def dinov3(acquire, costs, budget):
    initial = envelope(acquire(QUICK)("original"))
    stable = not initial["unresolved"] and initial["radius_pp"] <= TOL
    if not stable and costs[QUICK] + costs[LONG] <= budget + EPS:
        long = acquire(LONG)("original")
        score = None if long["degenerate"] else long["span_pp"] / 2
        report = score is not None and score <= TOL
        action = "report" if report else "flag"
        return Result(
            long["local"],
            report,
            score,
            "long_original",
            "initial-request raw-" + action,
            2,
            "quadrant_radius",
        )
    action = "report" if stable else "flag"
    return Result(
        initial["mid"],
        stable,
        initial["radius_pp"],
        "quick_original",
        "initial-" + action,
        1,
        "readout_radius",
    )


def dinov2(acquire, costs, budget):
    small = acquire(QUICK)("small")
    point, revision = small["estimate"], small["revision"]
    report = not small["uniform"] and revision <= TOL
    if not small["uniform"] and not report and costs[QUICK] + costs[SE] <= budget + EPS:
        distance = 100 * abs(acquire(SE)("soft") - point)
        report = distance <= TOL
        action = "report" if report else "flag"
        return Result(
            point,
            report,
            distance,
            small["mask"],
            "quick-request se-" + action,
            2,
            "SE_distance",
        )
    action = "report" if report else "flag"
    return Result(
        point, report, revision, small["mask"], "quick-" + action, 1, "revision"
    )
