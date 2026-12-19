import numpy as np
import diffraction as diff

def material_match_wide(
    q, weights, material, calibration,
    search_fraction=0.06
):

    shells = np.asarray(diff.REFLECTIONS[material])
    a0 = diff.REFERENCE[material]

    q = np.asarray(q, dtype=float)[:4]
    weights = np.asarray(weights, dtype=float)[:4]

    if (
        len(q) == 0 or len(q) != len(weights)
        or not np.isfinite(q).all()
        or not np.isfinite(weights).all()
        or np.any(q <= 0)
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid diffraction features")

    grid = np.linspace(
        a0 * (1 - search_fraction),
        a0 * (1 + search_fraction),
        1801
    )

    weights = (weights / weights.max()) ** 1.3

    tolerance = max(0.009, calibration * 0.75)

    theoretical = (
        shells[None, None, :]
        / grid[:, None, None]
    )

    distances = np.abs(
        q[None, :, None] - theoretical
    ).min(axis=2)

    scores = np.average(
        np.exp(-0.5 * (distances / tolerance)**2),
        axis=1,
        weights=weights
    )

    j = np.argmax(scores)

    return float(grid[j]), float(scores[j])


def analyse_known_material(pattern, calibration, material):

    if material not in diff.REFERENCE:
        raise ValueError("Unsupported material")

    if not np.isfinite(calibration) or calibration <= 0:
        raise ValueError("Invalid calibration")

    p = np.asarray(pattern, dtype=float)

    if (
        p.ndim != 2
        or not np.isfinite(p).all()
        or p.mean() <= 0
    ):
        raise ValueError("Invalid diffraction pattern")

    q, weights, coords = diff.extract_diffraction_features(
        p, calibration
    )

    valid_input = (
        np.isfinite(q)
        & (q > 0)
        & np.isfinite(weights)
        & (weights > 0)
    )

    q = q[valid_input]
    weights = weights[valid_input]

    if len(q) == 0:
        raise ValueError("No usable diffraction peaks")

    a_estimated, score = material_match_wide(
        q, weights, material, calibration
    )

    shells = np.asarray(diff.REFLECTIONS[material])

    distances = np.abs(
        q[:, None] - shells[None, :] / a_estimated
    )

    indices = distances.argmin(axis=1)

    residuals = distances.min(axis=1)

    tolerance = max(0.009, calibration * 0.75)

    indexed = (
        (residuals <= tolerance)
        & (weights >= 0.15 * weights.max())
    )

    distinct_shells = len(
        np.unique(indices[indexed])
    )

    reference = diff.REFERENCE[material]

    lattice_change = 100 * (
        a_estimated / reference - 1
    )

    return {
        "assumed_material": material,
        "lattice_parameter_A": float(a_estimated),
        "reference_A": float(reference),
        "lattice_change_percent": float(lattice_change),
        "match_score": float(score),
        "detected_peaks": int(len(q)),
        "indexed_peaks": int(indexed.sum()),
        "distinct_reflection_shells": int(distinct_shells),
        "requires_review": bool(
            distinct_shells < 3
            or abs(lattice_change) >= 5.9
        )
    }
