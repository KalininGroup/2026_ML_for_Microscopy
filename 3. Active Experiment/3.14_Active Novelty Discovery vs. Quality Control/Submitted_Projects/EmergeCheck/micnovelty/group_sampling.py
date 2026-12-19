"""Topography-only strata and two distinct follow-up measurements."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .models import NOVELTY


NEIGHBOR = "same_group_neighbor"
REPLICATE = "same_pixel_repeat"
NEIGHBOR_TOLERANCE = .25
REPEAT_TOLERANCE = .15
NEIGHBOR_CANDIDATES = 12


def partition(topography, kind, groups):
    """Build a compact integer partition from the public image alone."""
    image = np.asarray(topography, dtype=float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("The partition requires a finite, two-dimensional topography")
    if groups < 1 or groups > image.size:
        raise ValueError("Invalid number of acquisition groups")
    if kind == "slico":
        from skimage.segmentation import slic

        labels = slic(image, n_segments=groups, compactness=.1, slic_zero=True,
                      channel_axis=None, enforce_connectivity=True, start_label=0)
    elif kind == "blocks":
        side = int(np.sqrt(groups))
        if side**2 != groups or side > min(image.shape):
            raise ValueError("Equal blocks require a square group count that fits the image")
        rr, cc = np.indices(image.shape)
        labels = (rr * side // image.shape[0]) * side + cc * side // image.shape[1]
    else:
        raise ValueError(f"Unknown partition {kind}")
    return np.unique(labels, return_inverse=True)[1].reshape(image.shape)


@dataclass(frozen=True)
class GroupPlan:
    kind: str = "slico"
    groups: int = 64
    pixel_choice: str = "gp"
    neighbor_limit: int = 0
    repeat_limit: int = 0
    coverage_power: float = .5
    coverage_only: bool = False

    def start(self, image, max_repeats):
        return GroupSampling(partition(image, self.kind, self.groups), self,
                             min(self.repeat_limit, max_repeats))


@dataclass(frozen=True)
class FollowUp:
    kind: str
    source: int
    call: int
    status: str
    response: np.ndarray


class GroupSampling:
    def __init__(self, labels, plan, repeat_limit):
        self.labels = labels.ravel()
        self.shape = labels.shape
        self.counts = np.zeros(int(self.labels.max()) + 1, dtype=int)
        self.plan = plan
        self.remaining = {NEIGHBOR: plan.neighbor_limit, REPLICATE: repeat_limit}
        self.already_queued = {NEIGHBOR: set(), REPLICATE: set()}
        self.pending = deque()

    def choose(self, candidates, ucb, rng):
        groups = self.labels[candidates]
        # Within each group the denominator is constant, so its proposed pixel
        # is the GP-UCB winner. The region weight uses observed call counts only.
        weighted = ucb if self.plan.coverage_only else (
            np.maximum(ucb, 0) / (1 + self.counts[groups])**self.plan.coverage_power
        )
        best = int(np.argmax(weighted))
        if self.plan.pixel_choice == "random":
            return int(rng.choice(candidates[groups == groups[best]]))
        return int(candidates[best])

    def coverage(self, unseen, gp, covariates, rng):
        counts = self.counts[self.labels[unseen]]
        eligible = unseen[counts == counts.min()]
        selected = np.sort(rng.choice(eligible, min(len(eligible), 256), replace=False))
        return int(selected[np.argmax(gp.ucb(covariates[selected]))])

    def take(self, visited, gp, covariates):
        check = self.pending.popleft()
        if check.kind == REPLICATE:
            return check.source, check
        group = self.labels[check.source]
        eligible = np.flatnonzero((self.labels == group) & ~visited)
        r, c = divmod(check.source, self.shape[1])
        rr, cc = np.divmod(eligible, self.shape[1])
        distance = (rr - r)**2 + (cc - c)**2
        nearby = eligible[np.argsort(distance, kind="stable")[:NEIGHBOR_CANDIDATES]]
        return int(nearby[np.argmax(gp.ucb(covariates[nearby]))]), check

    def record(self, point, call, status, rarity, response, visited, slots, *, check=None, warmup=False):
        group = int(self.labels[point])
        self.counts[group] += 1
        outcome = None
        error = None
        if check is not None:
            outcome, error = compare_readings(check, status, response)
        elif not warmup:
            rare = rarity is not None and rarity >= NOVELTY
            repeat_eligible = rare and status in {"novelty", "inconclusive"}
            neighbor_eligible = status == "novelty" and np.any((self.labels == group) & ~visited)
            for kind, eligible in ((REPLICATE, repeat_eligible), (NEIGHBOR, neighbor_eligible)):
                if slots > len(self.pending) and eligible and self.remaining[kind] and group not in self.already_queued[kind]:
                    self.pending.append(FollowUp(kind, point, call, status, np.array(response, copy=True)))
                    self.remaining[kind] -= 1
                    self.already_queued[kind].add(group)
        return {"group": group, "groups_seen": int(np.count_nonzero(self.counts)),
                "source_call": None if check is None else check.call,
                "source_decision": None if check is None else check.status,
                "followup_outcome": outcome, "followup_error": error}


def compare_readings(check, decision, response):
    if decision not in {"novelty", "valid"}:
        return "inconclusive", None
    if check.status == "inconclusive":
        return ("recovered_candidate" if decision == "novelty" else "recovered_common"), None
    reference = check.response
    y = np.asarray(response)
    if reference.shape != y.shape or not np.isfinite(y).all():
        return "inconclusive", None
    span = max(float(np.ptp(np.quantile(reference, [.05, .95]))),
               float(np.ptp(np.quantile(y, [.05, .95]))), np.finfo(float).eps)
    error = float(np.sqrt(np.mean(((reference - y) / span)**2)))
    threshold = REPEAT_TOLERANCE if check.kind == REPLICATE else NEIGHBOR_TOLERANCE
    return ("corroborated" if decision == "novelty" and error <= threshold else "different"), error
