"""Reproduce the second shift check's donor-only, nominal 90% intervals.

These describe errors after acquisition. They never enter a purchase or release
decision. The two remaining specimens alternate as inner training and scoring
specimens, providing 264 overlapping donor measurements per outer fold.
"""

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .dataset import LONG, QUICK, SE, crop, data_file, fields, scan_id
from .files import check, rows
from .readouts import TOL
from .scoring import target_layer

RISK_CUTS = (0.05, 0.15, 0.30, 0.50)
PENALTY = 0.05


def features(row):
    """Recreate the recorded risk design at the default cap, where both routes fit."""
    point = float(row["estimate"])
    long = float(row["action"] == "L")
    se = float(row["action"] == "S")
    shift = 100 * abs(float(row["v3_point"]) - float(row["v3_initial"]))
    # The original fit encoded both the requested and the realised view.
    # These pairs coincide because the reference budget covers every request.
    return [
        point,
        abs(point - 0.5),
        math.log1p(float(row["v3_radius_pp"])),
        math.log1p(float(row["model_gap_pp"])),
        math.log1p(float(row["v2_revision_pp"])),
        math.log1p(shift),
        math.log1p(float(row["span_pp"])),
        math.log1p(float(row["hard_gap_pp"])),
        float(row["accepted"]),
        long,
        se,
        long,
        se,
        math.log1p(float(row["long_change_pp"])),
        math.log1p(float(row["paid_check_pp"])),
    ]


def fit(donors, errors):
    """Fit regularised logistic risk and group donor errors by predicted risk."""
    values = np.asarray([features(r) for r in donors])
    centre = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 0.05)
    design = np.clip((values - centre) / scale, -4, 4)
    target = (errors > TOL).astype(float)

    def objective(coef):
        logits = design @ coef[:-1] + coef[-1]
        residual = expit(logits) - target
        loss = np.mean(
            np.logaddexp(logits, 0.0) - target * logits
        ) + 0.5 * PENALTY * np.sum(coef[:-1] ** 2)
        gradient = np.r_[
            design.T @ residual / len(target) + PENALTY * coef[:-1], residual.mean()
        ]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800, "gtol": 1e-8, "ftol": 1e-12},
    )
    check(result.success, str(result.message))
    coef = result.x
    risks = expit(design @ coef[:-1] + coef[-1])
    bands = np.searchsorted(RISK_CUTS, risks, side="right")

    def interval(row):
        normalized = np.clip((np.asarray(features(row)) - centre) / scale, -4, 4)
        risk = float(expit(normalized @ coef[:-1] + coef[-1]))
        band = np.searchsorted(RISK_CUTS, risk, side="right")
        group = errors[bands == band]
        if len(group) < 10:
            group = errors
        rank = math.ceil(0.9 * (len(group) + 1))
        radius = float(np.sort(group)[rank - 1])
        point = 100 * float(row["estimate"])
        return risk, max(0.0, point - radius), min(100.0, point + radius)

    return interval


def forecasts(trace):
    """Reconstruct calibration errors exclusively from the two donor layers."""

    regions = {scan_id(r): r for r in fields()}
    specimens = {r["specimen"] for r in regions.values()}
    calibration = defaultdict(list)
    for row in rows(data_file("calibration.csv")):
        scan = int(row["scan"])
        check(
            regions[scan]["specimen"] == row["specimen"]
            and {row["outer"], row["trained"], row["specimen"]} == specimens,
            "Calibration fold leak",
        )
        calibration[row["outer"]].append(row)

    for held, donors in calibration.items():
        check(
            len(donors) == len({(r["scan"], r["window"]) for r in donors}) == 264,
            "Incomplete calibration",
        )
        masks = {
            scan: target_layer(r)
            for scan, r in regions.items()
            if r["specimen"] != held
        }
        errors = []
        for row in donors:
            target = crop(
                masks[int(row["scan"])], {"x": int(row["x"]), "y": int(row["y"])}
            )
            errors.append(100 * abs(float(row["estimate"]) - float(target.mean())))
        interval = fit(donors, np.asarray(errors))
        for order in trace:
            if order["panel"] == "shift2" and order["specimen"] == held:
                action = {QUICK: "Q", QUICK + "+" + SE: "S", QUICK + "+" + LONG: "L"}[
                    order["views"]
                ]
                risk, low, high = interval(order | {"action": action})
                yield {
                    "scan": int(order["scan"]),
                    "window": int(order["window"]),
                    "specimen": held,
                    "risk": risk,
                    "lower_pct": low,
                    "upper_pct": high,
                }
