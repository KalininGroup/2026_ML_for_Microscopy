"""A recording can reveal sensitivity or a mismatch. It cannot establish an absolute field."""
from pathlib import Path

import numpy as np

from .. import inputs
from . import origin


def inspector(object_data, reference_data, *, carrier, radius, shape=None, search=3, shifts=None):
    """Compare two arms using one supplied signed origin. Withhold every quantitative field."""
    a, b = [np.asarray(x) for x in (object_data, reference_data)]
    a, b = [v[None] if v.ndim == 2 else v for v in (a, b)]
    if any(v.ndim != 3 or not len(v) or v.dtype.kind not in "iuf" for v in (a, b)):
        raise ValueError("Use two finite intensity images or stacks.")
    if any(max(v.shape[1:]) > 8192 for v in (a, b)):
        raise ValueError("Use a native image up to 8192 pixels on a side.")
    if len(carrier) != 2 or not all(isinstance(i, int) for i in carrier):
        raise ValueError("Supply two signed integer Fourier coordinates.")
    n = tuple(shape or a.shape[1:])
    if len(n) != 2 or max(n) > 2048:
        raise ValueError("Choose an analysis grid no larger than 2048 on a side.")
    summary, _ = origin.assess(a, b, tuple(carrier), radius, shape=n, search=search, shifts=shifts)
    summary.pop("diagnostic_contrast_rad", None)
    summary["contrast_rad"] = None
    if summary.get("split"):
        for item in summary["split"].values():
            if isinstance(item, dict) and "contrast_rad" in item:
                item["diagnostic_difference_rad"] = item.pop("contrast_rad")
    warnings = summary["warnings"]
    steps = ["Check detector polarity, arm order, registration and an independent reference."]
    if "different_modal_peaks_keep_one_common_origin" in warnings:
        steps.append("Reprocess both arms at one common signed origin before interpreting any sign change.")
    if "shared_object_reference_frames" in warnings or "duplicate_frames_within_stack" in warnings:
        steps.append("Resolve duplicate or shared frames before treating halves as independent.")
    if "no_disjoint_halves" in warnings:
        steps.append("A single pair cannot establish repeatability.")
    if "repeatability_alert" in warnings:
        steps.append("Compare the object and reference changes separately before more repeats.")
    return dict(decision="withhold", quantitative_use=False, contrast_rad=None, interval_rad=None,
                authorized_tiles=0, object_frames=len(a), reference_frames=len(b), new_exposures=0,
                origin=list(carrier), radius=radius, analysis_grid=list(n), search=search,
                warnings=warnings, next_checks=steps, details=summary)


def load_stack(path):
    return inputs.array(Path(path), max_bytes=2**31)


def check_files(obj, ref, *, shifts=None, **options):
    offset = inputs.array(Path(shifts), max_bytes=4_000_000) if shifts else None
    return inspector(load_stack(obj), load_stack(ref), shifts=offset, **options)
