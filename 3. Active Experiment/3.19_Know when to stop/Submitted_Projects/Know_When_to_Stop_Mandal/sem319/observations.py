"""Access saved maps through an acquisition ledger specific to one policy run."""

import numpy as np

from .dataset import LONG, QUICK, SE, TAG_VIEW, site_key
from .files import check
from .readouts import EPS, metrics, occupancy


class Observation:
    """One position in a field archive. Cache computed statistics across controls."""

    def __init__(self, archive, site):
        self.archive = archive
        self.site = site
        self.prefix = site_key(site)
        self.arrays = {}
        self.readings = {}

    def array(self, tag, field):
        key = f"{self.prefix}_{tag}_{field}"
        # The archive elides a fixed head only when the logits are bit-identical.
        if field == "fixed" and key not in self.archive:
            key = f"{self.prefix}_{tag}_original"
        if key not in self.arrays:
            values = self.archive[key]
            expected_shape = () if tag == "se" else (64, 64)
            check(
                values.shape == expected_shape and np.isfinite(values).all(),
                f"Invalid {key}",
            )
            values.flags.writeable = False
            self.arrays[key] = values
        return self.arrays[key]

    def summary(self, view, field):
        key = view, field
        if key not in self.readings:
            if view == SE:
                check(field == "soft", "Invalid SE readout")
                value = float(self.array("se", "soft"))
                check(0 <= value <= 1, "Invalid SE confirmation")
            elif view == QUICK and field == "small":
                value = occupancy(
                    self.array("small", "prob"), self.array("small", "knn")
                )
            else:
                filtered = view == QUICK and field in ("g1q", "g1h", "g2q", "g2h")
                check(
                    view in (QUICK, LONG)
                    and (field in ("original", "fixed") or filtered),
                    "Readout unavailable from this exposure",
                )
                value = metrics(self.array("quick" if view == QUICK else "long", field))
            self.readings[key] = value
        return self.readings[key]


class Ledger:
    """Only acquire can extend the list of views. Mask generation is subject to it too."""

    def __init__(self, observation, costs, budget):
        self.observation = observation
        self.costs = costs
        self.budget = budget
        self.views = []

    @property
    def cost(self):
        return round(sum(self.costs[v] for v in self.views), 8)

    def acquire(self, view):
        check(
            (not self.views and view == QUICK)
            or (self.views == [QUICK] and view in (LONG, SE)),
            "Invalid acquisition order",
        )
        check(self.cost + self.costs[view] <= self.budget + EPS, "Over budget")
        self.views.append(view)
        return lambda field: self.summary(view, field)

    def summary(self, view, field):
        check(view in self.views, f"Unpaid readout from {view}")
        return self.observation.summary(view, field)

    def array(self, tag, field):
        check(TAG_VIEW[tag] in self.views, f"Unpaid score map from {tag}")
        return self.observation.array(tag, field)

    def source(self, tag):
        view = TAG_VIEW[tag]
        check(view in self.views, f"Unpaid pixels from {view}")
        return self.observation.site[view]
