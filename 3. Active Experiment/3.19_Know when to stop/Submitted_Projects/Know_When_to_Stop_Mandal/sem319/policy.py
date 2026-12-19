"""One anonymous field, one shared quick scan and at most one paid follow-up."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

from .dataset import LONG, QUICK, SE
from .files import check
from .readouts import EPS, TOL, envelope, guarded_long

DEFAULT_CAP = 10.5
METHODS = ("unified", "dinov3", "dinov2")


@dataclass(frozen=True)
class Result:
    """The estimate remains provisional on a flag. Scores are diagnostics in pp."""

    estimate: float
    report: bool
    score: float | None
    mask: str
    steps: str
    count: int
    score_type: str
    gap: float | None = None

    def __post_init__(self):
        check(
            isfinite(self.estimate) and 0 <= self.estimate <= 1, "Invalid area fraction"
        )
        check(
            self.score is None or (isfinite(self.score) and self.score >= 0),
            "Invalid diagnostic",
        )


@dataclass(frozen=True)
class Decision:
    result: Result
    reason: str
    v3_initial: float
    v3_radius_pp: float
    v3_point: float
    v3_ok: bool
    v2_point: float
    v2_revision_pp: float
    v2_flat: bool
    v3_readout: str
    se_point: float | None = None


def resolve_gap(first, original, v3, v2):
    """Use a stable BSE interval to bound the influence of a conflicting occupancy reading."""
    middle = (v3 + v2) / 2
    shift = 100 * abs(v3 - first["mid"])
    if first["unresolved"] or max(first["radius_pp"], shift) > TOL + EPS:
        # Without a stable anchor the mean is provisional and must remain flagged.
        return middle, False, None
    point = min(first["hi"], max(first["lo"], middle))
    distance = 100 * max(point - first["lo"], first["hi"] - point, abs(v3 - point))
    score = max(distance, original["span_pp"] / 2)
    return point, score <= TOL + EPS, score


def reprocess(quick):
    """Check a fixed head and, if unstable, two Gaussian versions of the same pixels."""
    fixed = envelope(quick("fixed"), include_hard=False)
    if not fixed["unresolved"] and fixed["radius_pp"] <= TOL:
        return fixed["mid"], True, "quick_fixed", []

    filters = []
    for scale in ("g1", "g2"):
        filters.append(scale)
        short_head = quick(scale + "q")
        long_head = quick(scale + "h")
        if short_head["degenerate"] or long_head["degenerate"]:
            continue
        spread = max(
            short_head["span_pp"],
            long_head["span_pp"],
            100 * abs(short_head["local"] - long_head["local"]),
            100 * abs(long_head["local"] - long_head["hard"]),
        )
        if spread <= 2 * TOL:
            return long_head["local"], True, scale + "h", filters
    return long_head["local"], False, "g2h", filters


def read_long(small, long):
    """Guard the local split, then try independent fixed thresholds on the two BSEs."""
    risk = guarded_long(long)
    passed = risk is not None and risk <= TOL + EPS
    if passed or small["uniform"]:
        return long["local"], passed, risk, "long_guard", "long_fixed"

    hard = small["threshold"]
    check(isfinite(hard) and 0 <= hard <= 1, "Invalid fixed occupancy count")
    distance = 100 * abs(hard - long["hard"])
    if not long["degenerate"] and distance <= TOL + EPS:
        return (hard + long["hard"]) / 2, True, distance, "fixed_gap", "mean_long_fixed"
    provisional = median((small["estimate"], long["hard"], long["local"]))
    return (
        provisional,
        False,
        None if long["degenerate"] else distance,
        "fixed_gap",
        "mean_long_fixed",
    )


def decide(acquire, costs, budget=DEFAULT_CAP):
    """Return a measurement and release decision without identifiers or annotations.

    acquire(view) charges the view and returns a callable for its readouts.
    All estimates are fractions. A 0.05 difference corresponds to 5 pp.
    """
    check(
        all(isfinite(costs[v]) and costs[v] > 0 for v in (QUICK, SE, LONG)),
        "Expected finite positive dwell prices",
    )
    check(isfinite(budget) and budget + EPS >= costs[QUICK], "Quick BSE exceeds budget")

    quick = acquire(QUICK)
    original = quick("original")
    first = envelope(original)
    small = quick("small")
    v2 = small["estimate"]
    check(
        isfinite(v2)
        and 0 <= v2 <= 1
        and isfinite(small["revision"])
        and small["revision"] >= 0,
        "Invalid DINOv2 reading",
    )
    v3 = first["mid"]
    mask = "quick_original"
    steps = ["three", "occupancy"]
    encodes = 2
    stable = not first["unresolved"] and first["radius_pp"] <= TOL + EPS
    if not stable or (not small["uniform"] and 100 * abs(v3 - v2) > TOL + EPS):
        # Both raw heads use the same encoding. Only filtered views add passes.
        v3, stable, mask, filters = reprocess(quick)
        steps.extend(["digital", *filters])
        encodes += len(filters)

    gap = 100 * abs(v3 - v2)

    def finish(point, accepted, score, kind, support, reason, se=None):
        path = " ".join([*steps, "report" if accepted else "flag"])
        result = Result(point, accepted, score, support, path, encodes, kind, gap)
        return Decision(
            result,
            reason,
            first["mid"],
            first["radius_pp"],
            v3,
            stable,
            v2,
            small["revision"],
            small["uniform"],
            mask,
            se,
        )

    if not stable or small["uniform"]:
        reason = "unstable BSE" if not stable else "flat occupancy"
        if costs[QUICK] + costs[LONG] > budget + EPS:
            point, outline = (v3, mask) if small["uniform"] else (v2, small["mask"])
            return finish(
                point, False, None, "budget", outline, reason + ", no long budget"
            )
        steps.append("long-request")
        long = acquire(LONG)("fixed")
        encodes += 1
        reading = read_long(small, long)
        if reading[3] == "fixed_gap":
            steps.append("fixed-counts")
        return finish(*reading, reason)

    if gap > TOL + EPS:
        # The same DINOv2 probe on SE cannot provide an independent second vote.
        steps.append("bounded")
        point, accepted, score = resolve_gap(first, original, v3, v2)
        return finish(
            point, accepted, score, "BSE_support", "mean_" + mask, "model gap"
        )

    if small["revision"] > TOL + EPS:
        reason = "occupancy revision"
        if costs[QUICK] + costs[SE] > budget + EPS:
            return finish(
                v2, False, None, "budget", small["mask"], reason + ", no SE budget"
            )
        steps.append("se-request")
        se = acquire(SE)("soft")
        check(isfinite(se) and 0 <= se <= 1, "Invalid SE reading")
        encodes += 1
        distance = 100 * abs(se - v2)
        # SE gates the DINOv2 count. Only the outline uses both checked quick maps.
        return finish(
            v2,
            distance <= TOL + EPS,
            distance,
            "SE_distance",
            "small_ranked_" + mask,
            reason,
            se,
        )

    return finish(
        (v3 + v2) / 2,
        True,
        max(gap, small["revision"]),
        "agreement",
        "mean_" + mask,
        "consistent BSE readings",
    )
