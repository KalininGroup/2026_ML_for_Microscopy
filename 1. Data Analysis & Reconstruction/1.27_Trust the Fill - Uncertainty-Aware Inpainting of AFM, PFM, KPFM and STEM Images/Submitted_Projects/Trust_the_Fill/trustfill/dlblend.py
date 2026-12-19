"""Fit and evaluate the mask-specific DLBlend used for the submission."""

from collections import Counter, defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from .adapters import make_input
from .api import MASKS, Prediction
from .calibration import Calibrator
from .metrics import evaluate

SEED = 152026
MEMBERS = ("lama", "unet", "diffusion", "strongweight")
RIDGE = 0.02
_REGION_COUNT = 3


def _depth_membership(mask, kind):
    # The original fit computed error products in three soft regions and then
    # summed over both region axes. Retain that arithmetic for rounding parity.
    centres = np.log1p((4, 16, 48) if kind == "cutoff" else (1, 4, 12))
    depth = np.log1p(distance_transform_edt(mask))
    return np.stack([np.interp(depth, centres, row) for row in np.eye(_REGION_COUNT)])


def _error_products(case, stack):
    known = case.truth[~np.isnan(case.truth)]
    scale = float(np.ptp(known)) or 1.0
    errors = (
        stack[:, case.holdout].astype(np.float64) - case.truth[case.holdout]
    ) / scale
    membership = _depth_membership(np.isnan(case.truth) | case.holdout, case.mask_kind)
    factors = membership.astype(np.float32)[:, None, case.holdout]
    split = (factors * errors[None, :, :]).reshape(-1, errors.shape[1])
    return split @ split.T / errors.shape[1]


def _fit(cases, grams, anchor):
    # Equal weight per channel/mask cell, per image, then per case in that image.
    repeats = Counter((c.dataset, c.mask_kind, c.image_id) for c in cases)
    images = Counter((dataset, kind) for dataset, kind, _ in repeats)
    importance = np.array(
        [
            1
            / (
                len(images)
                * images[c.dataset, c.mask_kind]
                * repeats[c.dataset, c.mask_kind, c.image_id]
            )
            for c in cases
        ]
    )
    count = len(MEMBERS)
    grams = grams.reshape(len(cases), _REGION_COUNT, count, _REGION_COUNT, count).sum(
        axis=(1, 3)
    )

    def nrmse(weights):
        squared = np.einsum("i,nij,j->n", weights, grams, weights)
        return float(importance @ np.sqrt(np.maximum(squared, 0)))

    reference = nrmse(anchor)
    if reference == 0:
        return anchor.copy()

    def objective(weights):
        return nrmse(weights) / reference + RIDGE * float(
            np.sum((weights - anchor) ** 2)
        )

    result = minimize(
        objective,
        anchor,
        method="SLSQP",
        bounds=[(0, 1)] * count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        options={"maxiter": 300},
    )
    chosen = result.x if result.success and result.fun <= objective(anchor) else anchor
    weights = np.clip(chosen, 0, None)
    return weights / weights.sum()


def fit_weights(cases, member_stack):
    """Fit a global anchor, then one nonnegative simplex vector per mask kind."""
    if {c.mask_kind for c in cases} != set(MASKS):
        raise ValueError("Every mask kind requires at least one calibration case")
    grams = np.stack([_error_products(case, member_stack(case)) for case in cases])
    anchor = _fit(cases, grams, np.full(len(MEMBERS), 1 / len(MEMBERS)))
    by_mask = {}
    for kind in MASKS:
        indices = [i for i, case in enumerate(cases) if case.mask_kind == kind]
        by_mask[kind] = _fit(
            [cases[i] for i in indices], grams[indices], anchor
        ).tolist()
    return by_mask


def mean_prediction(stack, weights):
    """Use a single vector for the entire image."""
    return Prediction(np.einsum("m,mhw->hw", weights, stack))


def _fold_prediction(stack, weights, x, *, calibration=False):
    # The development code used the same weight vector in each soft region.
    # Their memberships sum to one. Retain its float32/float64 evaluation order.
    membership = _depth_membership(x.mask, x.mask_kind)
    if calibration:
        membership = membership.astype(np.float32)
    repeated = np.repeat(np.asarray(weights)[None, :], _REGION_COUNT, axis=0)
    return Prediction(
        np.einsum("rhw,rm,mhw->hw", membership, repeated, stack, optimize=True)
    )


def fit_fold(calibration_cases, validation_cases, member_stack, pooled):
    """Fit one rotation and contribute its held-out residuals to export calibration."""
    weights = fit_weights(calibration_cases, member_stack)
    calibrator = Calibrator("distance")
    for case in calibration_cases:
        x = make_input(case, {}, SEED)
        prediction = _fold_prediction(
            member_stack(case), weights[case.mask_kind], x, calibration=True
        )
        calibrator.update(
            x, prediction, case.truth, case.holdout, case.image_id, case.group_id
        )

    rows = []
    for case in validation_cases:
        x = make_input(case, {}, SEED)
        stack = member_stack(case)
        shares = weights[case.mask_kind]
        prediction = _fold_prediction(stack, shares, x)
        std = calibrator.predict(x, prediction)
        pooled.update(
            x,
            mean_prediction(stack, shares),
            case.truth,
            case.holdout,
            case.image_id,
            case.group_id,
        )
        rows.append(
            {
                "case_id": case.case_id,
                "dataset": case.dataset,
                "mask_kind": case.mask_kind,
                "image_id": case.image_id,
                **evaluate(case.truth, case.holdout, prediction.mean, std),
            }
        )
    return weights, calibrator.state(), rows


def overall_metrics(rows):
    """Average each metric over repeats, then images, then channel/mask cells."""
    overall = {}
    for metric in ("nrmse", "crps", "ssim", "coverage_90", "calib_error"):
        by_image = defaultdict(list)
        for row in rows:
            if row[metric] is not None:
                by_image[row["dataset"], row["mask_kind"], row["image_id"]].append(
                    row[metric]
                )
        by_cell = defaultdict(list)
        for (dataset, kind, _), values in by_image.items():
            by_cell[dataset, kind].append(np.mean(values))
        overall[metric] = (
            float(np.mean([np.mean(values) for values in by_cell.values()]))
            if by_cell
            else None
        )
    return overall
