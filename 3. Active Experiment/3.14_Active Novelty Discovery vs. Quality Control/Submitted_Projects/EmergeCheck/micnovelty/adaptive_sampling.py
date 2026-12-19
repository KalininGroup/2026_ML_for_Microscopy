"""Refine topographic strata using only spectra acquired and accepted online."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.segmentation import slic, watershed

from .group_sampling import GroupPlan, GroupSampling, partition


PROBE = "spectral_boundary_probe"
SCANS = (40, 80, 120, 160)
MIN_ACCEPTED = 16
MIN_CHILD_SIZE = 6
MAX_SPLITS = 12
MAX_PROBES = 8


def _scale(image):
    low, high = np.quantile(image, [.02, .98])
    return np.clip((image - low) / max(high - low, np.finfo(float).eps), 0, 1)


def _slic_channels(features, groups):
    return np.unique(slic(features, n_segments=groups, compactness=.1, slic_zero=True,
                          channel_axis=-1, convert2lab=False, enforce_connectivity=True,
                          start_label=0), return_inverse=True)[1].reshape(features.shape[:2])


def _terrain_channels(image):
    z = _scale(image)
    low = ndimage.uniform_filter(z, size=5, mode="nearest")
    variance = np.maximum(ndimage.uniform_filter(z**2, size=5, mode="nearest") - low**2, 0)
    gradient = np.hypot(*np.gradient(z))
    return np.stack((z, .4 * _scale(gradient), .4 * _scale(np.sqrt(variance))), axis=-1)


@dataclass(frozen=True)
class RefinementPlan(GroupPlan):
    coverage_only: bool = True
    mode: str = "posterior"
    weight: float = .30
    contrast: float = .24
    probe_limit: int = 0

    def start(self, image, max_repeats):
        if self.mode not in {"texture", "posterior", "local"}:
            raise ValueError(f"Unknown refinement mode {self.mode}")
        if self.mode == "texture":
            return GroupSampling(_slic_channels(_terrain_channels(image), self.groups), self, 0)
        return RefinementSampling(partition(image, self.kind, self.groups), image, self)


@dataclass(frozen=True)
class Anchor:
    pixel: int
    call: int
    signal: np.ndarray
    span: float

    @classmethod
    def from_reading(cls, point, call, response):
        vector = np.asarray(response, dtype=float).copy()
        lo, hi = np.quantile(vector, [.05, .95])
        return cls(point, call, vector, max(float(hi - lo), np.finfo(float).eps))

    def distance(self, other):
        return float(np.sqrt(np.mean(((self.signal - other.signal) / max(self.span, other.span))**2)))


@dataclass(frozen=True)
class Probe:
    first: Anchor
    second: Anchor
    kind: str = PROBE


class RefinementSampling(GroupSampling):
    def __init__(self, labels, image, plan):
        super().__init__(labels, plan, 0)
        # Match SLICO's initial min-max scaling so a neutral spectral layer leaves it unchanged.
        self.topography = (image - np.min(image)) / (np.ptp(image) or 1.)
        self.elevation = _scale(np.hypot(*np.gradient(_scale(image))))
        self.pixel_calls = np.zeros(self.labels.size, dtype=np.int32)
        self.anchors = {}
        self.probed = set()
        self.closed = set()
        self.remaining_probes = plan.probe_limit
        self.revisions = 0

    def _remap(self, labels):
        self.labels = np.asarray(labels, dtype=int).ravel().copy()
        # Reassign every previously paid call after a change in group boundaries.
        self.counts = np.bincount(self.labels, weights=self.pixel_calls,
                                  minlength=int(self.labels.max()) + 1).astype(int)

    def take(self, visited, gp, covariates):
        probe = self.pending.popleft()
        group = self.labels[probe.first.pixel]
        candidates = np.flatnonzero((self.labels == group) & ~visited)
        midpoint = (
            np.asarray(divmod(probe.first.pixel, self.shape[1]))
            + np.asarray(divmod(probe.second.pixel, self.shape[1]))
        ) / 2
        cr, cc = np.divmod(candidates, self.shape[1])
        dist = (cr - midpoint[0])**2 + (cc - midpoint[1])**2
        closest = candidates[np.argsort(dist, kind="stable")[:8]]
        _, uncertainty = gp.posterior(covariates[closest])
        return int(closest[np.argmax(uncertainty)]), probe

    def record(self, point, call, status, rarity, response, visited, slots, *, check=None, warmup=False):
        entry = super().record(point, call, status, rarity, response, visited, slots, warmup=warmup)
        if check is not None:
            entry["source_call"] = check.first.call
        return entry

    def _posterior_partition(self, gp, covariates):
        blocks = [gp.posterior(covariates[i:i + 1024]) for i in range(0, len(covariates), 1024)]
        mean = np.concatenate([block[0] for block in blocks])
        sd = np.concatenate([block[1] for block in blocks])
        confidence = np.clip(1 - sd / np.sqrt(gp.variance), 0, 1)
        spectral = .5 + confidence * (np.clip(mean, 0, 1) - .5)
        features = np.stack((self.topography, self.plan.weight * spectral.reshape(self.shape)), axis=-1)
        updated = _slic_channels(features, self.plan.groups)
        if not np.array_equal(updated.ravel(), self.labels):
            self._remap(updated)
            return True
        return False

    def _split(self, group, first, second, support, support_side):
        plane = self.labels.reshape(self.shape)
        rr, cc = np.where(plane == group)
        rows, cols = slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1)
        mask = plane[rows, cols] == group
        markers = np.zeros(mask.shape, dtype=np.int32)
        p, q, z = [(r - rows.start, c - cols.start) for r, c in
                   (divmod(a.pixel, self.shape[1]) for a in (first, second, support))]
        markers[p], markers[q] = 1, 2
        children = watershed(self.elevation[rows, cols], markers, mask=mask, connectivity=1, compactness=.035)
        if children[z] != support_side or np.any(children[mask] == 0):
            return False
        for side in (1, 2):
            component = children == side
            if component.sum() < MIN_CHILD_SIZE or ndimage.label(component)[1] != 1:
                return False
        # One split per original region. Reuse its ID for the first child.
        new_id = int(self.labels.max()) + 1
        plane[rows, cols][children == 2] = new_id
        self.closed.update((group, new_id))
        self._remap(plane)
        return True

    def _support(self, group, first, second, third):
        distances = (first.distance(third), second.distance(third))
        side = int(np.argmin(distances))
        if min(distances) > .15 or abs(distances[0] - distances[1]) < .08:
            return False
        return self._split(group, first, second, third, side + 1)

    def _local(self, group, item, visited, slots, check):
        previous = self.anchors.setdefault(group, [])
        if check is not None:
            split = self._support(group, check.first, check.second, item)
            previous.append(item)
            return split, "probe_confirmed" if split else "probe_disagreed", (check.first.call, check.second.call)
        candidates = []
        for index, first in enumerate(previous):
            for second in previous[index + 1:]:
                if first.distance(second) >= self.plan.contrast and self._support(group, first, second, item):
                    return True, "passive_confirmed", (first.call, second.call)
            contrast = item.distance(first)
            if contrast >= self.plan.contrast:
                candidates.append((contrast, first))
        previous.append(item)
        del previous[:-10]
        if (candidates and slots and self.remaining_probes and group not in self.probed
                and np.any((self.labels == group) & ~visited)):
            _, first = max(candidates, key=lambda pair: pair[0])
            self.pending.append(Probe(first, item))
            self.probed.add(group)
            self.remaining_probes -= 1
            return False, "probe_queued", (first.call, item.call)
        return False, None, ()

    def refine(self, row, point, response, visited, followup, gp, covariates):
        self.pixel_calls[point] += 1
        split, event = False, None
        anchors = ()
        if self.plan.mode == "posterior" and row["call"] in SCANS and gp.n >= MIN_ACCEPTED:
            split = self._posterior_partition(gp, covariates)
            event = "posterior_update" if split else None
        elif self.plan.mode == "local":
            group = int(self.labels[point])
            if not row["accepted"] and followup is not None:
                event = "probe_failed_qc"
            elif row["accepted"] and group not in self.closed and self.revisions < MAX_SPLITS:
                item = Anchor.from_reading(point, row["call"], response)
                if row["strategy"] == "warmup":
                    self.anchors.setdefault(group, []).append(item)
                else:
                    split, event, anchors = self._local(group, item, visited, row["remaining"], followup)
        self.revisions += int(split)
        row.update({
            "refinement_event": event, "partition_changed": split, "partition_size": int(self.labels.max()) + 1,
            "second_source_call": None if followup is None else followup.second.call,
            "refinement_anchor_calls": ",".join(map(str, anchors)),
        })
