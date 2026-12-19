
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import gaussian_filter1d
from skimage.feature import peak_local_max

REFERENCE = {
    "au": 4.078,
    "si": 5.431,
    "sto": 3.905
}

def allowed_reflections(material):

    shells = set()

    for h in range(-8, 9):
        for k in range(-8, 9):
            for l in range(-8, 9):

                n = h*h + k*k + l*l

                if n == 0:
                    continue

                # FCC reflection conditions
                if material in ["au", "si"]:
                    if not (h % 2 == k % 2 == l % 2):
                        continue

                # Additional diamond cubic conditions
                if material == "si":
                    if h % 2 == 0 and (h+k+l) % 4 != 0:
                        continue

                shells.add(n)

    return np.sqrt(sorted(shells))


def extract_diffraction_features(pattern, calibration):

    p = np.asarray(pattern, dtype=float)
    p = p / p.mean()

    cy, cx = (np.array(p.shape) - 1) / 2

    yy, xx = np.indices(p.shape)
    radius = np.hypot(yy-cy, xx-cx)

    # Calibration-aware filtering
    sigma = max(1, 0.017 / calibration)

    enhanced = (
        gaussian_filter(p, sigma)
        - gaussian_filter(p, 3*sigma)
    )

    # Remove central beam and nearby interference
    enhanced[radius * calibration < 0.19] = 0

    peaks = peak_local_max(
        enhanced,
        min_distance=max(3, int(0.07/calibration)),
        threshold_rel=0.09,
        exclude_border=max(3, int(sigma)),
        num_peaks=50
    )

    coordinates = []
    intensities = []

    for y, x in peaks:

        R = max(2, int(np.ceil(0.045/calibration)))

        y0 = max(0, y-R)
        y1 = min(p.shape[0], y+R+1)

        x0 = max(0, x-R)
        x1 = min(p.shape[1], x+R+1)

        Y, X = np.mgrid[y0:y1, x0:x1]

        weights = np.maximum(
            enhanced[y0:y1, x0:x1], 0
        )

        weights *= (
            (Y-y)**2 + (X-x)**2 <= R**2
        )

        if weights.sum() <= 0:
            continue

        yc = np.sum(Y*weights) / weights.sum()
        xc = np.sum(X*weights) / weights.sum()

        coordinates.append([yc, xc])
        intensities.append(enhanced[y, x])

    coordinates = np.asarray(coordinates).reshape(-1, 2)
    intensities = np.asarray(intensities)

    q = np.linalg.norm(
        coordinates - [cy, cx],
        axis=1
    ) * calibration

    return q, intensities, coordinates


def material_match(q, weights, material, calibration):

    shells = REFLECTIONS[material]
    a0 = REFERENCE[material]

    # Use strongest features for initial identification
    q = q[:4]
    weights = weights[:4]

    grid = np.linspace(
        a0*0.99,
        a0*1.01,
        301
    )

    weights = (weights / weights.max())**1.3

    tolerance = max(
        0.009,
        calibration*0.75
    )

    theoretical = (
        shells[None, None, :]
        / grid[:, None, None]
    )

    distances = np.abs(
        q[None, :, None] - theoretical
    ).min(axis=2)

    scores = np.average(
        np.exp(
            -0.5*(distances/tolerance)**2
        ),
        axis=1,
        weights=weights
    )

    j = np.argmax(scores)

    return float(grid[j]), float(scores[j])


def weighted_median(values, weights):

    order = np.argsort(values)

    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(weights)

    index = np.searchsorted(
        cumulative,
        weights.sum()/2
    )

    return float(values[index])


def analyse_diffraction(pattern, calibration):

    q, weights, coords = extract_diffraction_features(
        pattern, calibration
    )

    if len(q) == 0:
        raise ValueError("No diffraction peaks detected")

    matches = {
        material: material_match(
            q, weights, material, calibration
        )
        for material in REFERENCE
    }

    ranking = sorted(
        matches,
        key=lambda m: matches[m][1],
        reverse=True
    )

    material = ranking[0]
    a0 = REFERENCE[material]

    shells = REFLECTIONS[material]

    indices = np.abs(
        q[:, None] - shells[None, :] / a0
    ).argmin(axis=1)

    individual_a = shells[indices] / q

    # Reject inconsistent and weak reflections
    valid = (
        (np.abs(individual_a/a0 - 1) < 0.025)
        & (weights >= 0.15*weights.max())
    )

    if valid.sum() > 0:

        a_estimated = weighted_median(
            individual_a[valid],
            weights[valid]*q[valid]**2
        )

    else:
        a_estimated = matches[material][0]

    confidence_margin = (
        matches[ranking[0]][1]
        - matches[ranking[1]][1]
    )

    return {
        "specimen": material,
        "a_A": a_estimated,
        "match_score": matches[material][1],
        "confidence_margin": confidence_margin,
        "detected_peaks": len(q),
        "indexed_peaks": int(valid.sum()),
        "requires_review": (
            confidence_margin < 0.08
            or valid.sum() < 3
        )
    }


def refine_gold_lattice(pattern, calibration):

    p = np.asarray(pattern, dtype=float)

    cy, cx = (np.array(p.shape) - 1) / 2

    yy, xx = np.indices(p.shape)

    radius = np.hypot(
        yy - cy, xx - cx
    ) * calibration

    step = calibration

    bins = np.floor(
        radius / step
    ).astype(int)

    counts = np.bincount(bins.ravel())

    intensity = np.bincount(
        bins.ravel(),
        weights=p.ravel()
    )

    q = (
        np.arange(len(counts)) + 0.5
    ) * step

    profile = intensity / np.maximum(
        counts, 1
    )

    smooth = gaussian_filter1d(profile, 1)

    background = gaussian_filter1d(
        profile,
        max(3, 0.055 / step)
    )

    signal = smooth - background

    # Gold FCC (111) reflection
    q_expected = np.sqrt(3) / REFERENCE["au"]

    region = np.where(
        (abs(q - q_expected) < 0.025)
        & (counts >= 20)
        & (q < radius.max() - 0.015)
    )[0]

    if len(region) < 3:
        return np.nan

    j = region[np.argmax(signal[region])]

    if j in [region[0], region[-1]]:
        return np.nan

    if signal[j] <= 0:
        return np.nan

    # Subpixel quadratic refinement
    denominator = (
        signal[j-1]
        - 2*signal[j]
        + signal[j+1]
    )

    offset = 0

    if denominator < 0:

        offset = (
            0.5 *
            (signal[j-1] - signal[j+1])
            / denominator
        )

    q_refined = q[j] + offset*step

    return float(np.sqrt(3) / q_refined)



REFLECTIONS = {
    m: allowed_reflections(m)
    for m in REFERENCE
}
