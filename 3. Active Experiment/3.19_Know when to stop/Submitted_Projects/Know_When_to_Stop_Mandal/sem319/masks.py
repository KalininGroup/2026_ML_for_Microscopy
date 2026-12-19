"""Explanatory masks for native, ranked and fixed-area readouts."""

import numpy as np
from scipy.special import expit

from .dataset import LONG, PIXELS, QUICK, SE
from .files import check
from .pixels import interpolate, support
from .readouts import threshold


def native_mask(ledger, name, estimate):
    """Use a native split if it defines the point. Keep any auxiliary mask explicit."""
    if name.startswith("small_"):
        v = ledger.array("small", "prob")
        if name == "small_adaptive":
            positive = v >= ledger.summary(QUICK, "small")["adaptive_cut"]
        elif name == "small_neighbors":
            positive = ledger.array("small", "knn") >= 0.5
        else:
            positive = v >= 0.5
        return np.repeat(np.repeat(positive, 16, axis=0), 16, axis=1)
    if name.startswith("quick_"):
        dense = interpolate(ledger.array("quick", name[6:]))
        m = support(dense, estimate)
    else:
        z = (
            ledger.array("long", name[5:])
            if name.startswith("long_")
            else ledger.array("quick", name)
        )
        cut = threshold(z)
        dense = interpolate(z)
        m = dense >= cut if cut is not None else support(dense, estimate)
    check(
        abs(estimate - m.mean()) <= 0.5 / PIXELS + 1e-10,
        "Mask count differs from predicted area",
    )
    return m


def mask_for(ledger, order):
    """Rank pixels from the two contributing maps up to the predicted area."""
    name, point = order["mask"], order["estimate"]
    if name.startswith("small_ranked_"):
        check(
            order["method"] == "unified"
            and order["views"] == QUICK + "+" + SE
            and order["reason"] == "occupancy revision"
            and point == order["v2_point"],
            "Expected an SE check of the revised occupancy",
        )
        check(
            ledger.source("quick") == ledger.source("small") == order["quick_sha256"],
            "The outline and measurement must use the same quick pixels",
        )
        source = name.removeprefix("small_ranked_")
    elif name.startswith("mean_"):
        source = name.removeprefix("mean_")
    else:
        return native_mask(ledger, name, point)
    if source == "long_fixed":
        check(order["views"] == QUICK + "+" + LONG, "Unpaid long score map")
        scores = expit(interpolate(ledger.array("long", "fixed")))
    else:
        key = source.removeprefix("quick_")
        scores = expit(interpolate(ledger.array("quick", key)))
    scores += interpolate(ledger.array("small", "prob"))
    return support(scores, point)
