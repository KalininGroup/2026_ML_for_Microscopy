"""Label-free acquisition and decision logic."""

from dataclasses import dataclass

from reliable_sem.core import Replay

from .forest import Estimate


LOW, HIGH_BSE, HIGH_SE = "bse_low", "bse_high", "se_high"


def eligible(risk, cutoff):
    return cutoff is not None and risk <= cutoff


def cutoff_for_zero_wrong(risks, errors, tolerance):
    """Largest observed risk whose full <= prefix has no validation failure."""
    failures = [risk for risk, error in zip(risks, errors, strict=True) if error > tolerance]
    first_failure = min(failures, default=float("inf"))
    return max((risk for risk in risks if risk < first_failure), default=None)


@dataclass(frozen=True)
class Decision:
    estimate: Estimate
    accepted: bool
    requested: tuple
    cost: float
    actions: tuple
    low_risk_pp: float | None
    final_risk_pp: float | None


class ForestObservations:
    """Request each charged view before consulting the fold's prediction cache."""

    def __init__(self, forest):
        self.forest = forest
        self.cache = {}
        self.pairs = {}

    def observe(self, roi, replay, view):
        observation = replay.request(view)
        key = roi, view
        if key not in self.cache:
            self.cache[key] = self.forest.predict(observation.image, observation.view)
        return self.cache[key]

    def low(self, roi, replay):
        low = self.observe(roi, replay, LOW)
        return low.estimate, low.tree_area_sd_pp

    def high_pair(self, roi, replay):
        bse = self.observe(roi, replay, HIGH_BSE)
        se = self.observe(roi, replay, HIGH_SE)
        if roi not in self.pairs:
            self.pairs[roi] = self.forest.fuse(bse, se)
        return self.pairs[roi]


def finalize(replay, estimate, accepted, low_risk, final_risk):
    actions = ("upgrade",) if len(replay.requested) > 1 else ()
    actions += ("accept" if accepted else "hold",)
    return Decision(estimate, accepted, tuple(replay.requested), float(replay.cost),
                    actions, low_risk, final_risk)


def sequential(regions, images, observations, cutoffs, slots):
    decisions = []
    for region in regions:
        roi = region["roi"]
        replay = Replay(region, images)
        estimate, low_risk = observations.low(roi, replay)
        final_risk = low_risk
        accept = eligible(low_risk, cutoffs["low"])
        if not accept and slots > 0:
            estimate, final_risk = observations.high_pair(roi, replay)
            slots -= 1
            accept = eligible(final_risk, cutoffs["high_pair"])
        decisions.append(finalize(replay, estimate, accept, low_risk, final_risk))
    return decisions


def forest_control(regions, images, observations, upgrades, *, cutoffs=None,
                   single_high=False):
    """External allocation for fixed-view and matched-random comparators."""
    decisions = []
    for i, region in enumerate(regions):
        roi = region["roi"]
        replay = Replay(region, images)
        estimate, low_risk = observations.low(roi, replay)
        final_risk = low_risk
        stage = "low"
        if i in upgrades:
            if single_high:
                high = observations.observe(roi, replay, HIGH_BSE)
                estimate, final_risk = high.estimate, high.tree_area_sd_pp
            else:
                estimate, final_risk = observations.high_pair(roi, replay)
            stage = "high_pair"
        accept = cutoffs is None or eligible(final_risk, cutoffs[stage])
        decisions.append(finalize(replay, estimate, accept, low_risk, final_risk))
    return decisions


class StarterReplay:
    """All lows first, as in the upstream batch gate."""

    def __init__(self, regions, images, model, gate):
        self.regions, self.images, self.model, self.gate = regions, images, model, gate
        self.predictions = {}

    def prediction(self, region, replay, view):
        observation = replay.request(view)
        key = region["roi"], view
        if key not in self.predictions:
            self.predictions[key] = self.model.predict(observation.image, observation.view)
        return self.predictions[key]

    def lows(self):
        replays = [Replay(region, self.images) for region in self.regions]
        low = [self.prediction(region, replay, LOW)
               for region, replay in zip(self.regions, replays, strict=True)]
        risks = [100 * self.gate.error_score(p) for p in low]
        return replays, low, risks

    def rank(self):
        _, _, risks = self.lows()
        return sorted(range(len(risks)), key=lambda i: -risks[i])

    def decide(self, upgrades, *, cutoff=None, training_mean=None):
        replays, predictions, risks = self.lows()
        decisions = []
        for i, (region, replay, prediction, risk) in enumerate(
                zip(self.regions, replays, predictions, risks, strict=True)):
            if i in upgrades:
                prediction = self.prediction(region, replay, HIGH_BSE)
            estimate = (Estimate(prediction.fraction, prediction.mask) if training_mean is None
                        else Estimate(training_mean, None))
            decisions.append(finalize(replay, estimate, cutoff is None or risk <= cutoff,
                                      risk, risk))
        return decisions
