"""Estimate a possible multiplicative sensitivity change for a separate, retrospective map."""

import numpy as np


def estimated_log_gain(values, roles, references, checks, warning, alarm):
    """Infer gain in log10 units ONLY from observed reference pairs after a warning.

    Leave gaps before the last healthy check untouched. Interpolate from there,
    and hold the last estimate through the end. Never alter a stopped scan.
    The input values and reference site indices are in acquisition order.
    """
    values = np.asarray(values, dtype=float)
    zero = np.zeros_like(values)
    if warning is None or alarm is not None or len(references) != 2:
        return zero
    baseline = values[list(references)]
    times, offsets = [roles.count("seed")], [0.0]
    for end, _, _ in checks:
        if end < warning:
            times[0] = end
            continue
        if list(roles[end - 2 : end]) != ["reference", "reference"]:
            # A single reference at or above the warning threshold suggests recovery.
            times.append(end)
            offsets.append(0.0)
            continue
        ratios = values[end - 2 : end] - baseline
        times.append(end)
        # Avoid extrapolating beyond the stop threshold, even with one corrupted reference.
        offsets.append(float(np.clip(np.mean(ratios), np.log10(0.5), 0.0)))
    return np.interp(np.arange(1, len(values) + 1), times, offsets)
