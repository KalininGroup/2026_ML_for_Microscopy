"""Crystals only: read the change from the strength and the position of the lattice fringes.

A settling holder smears the image along one known direction, which weakens each fringe by a known amount. A focus or
astigmatism step changes the fringes in another way, all at once.
Drift missing from the stage log moves them off the logged place.
"""
from itertools import combinations

import numpy as np

from origin.frames import Series, displacement_peaks


def fringe_strengths(s: Series, cfg: dict):
    """Noise-free power of the strongest fringes in every frame, read from the same piece of specimen."""
    place = np.rint(s.stage_px).astype(int)
    corner = place.max(0) - place
    n = s.frames.shape[-1] - int((place.max(0) - place.min(0)).max())
    window, f = np.outer(np.hanning(n), np.hanning(n)), np.fft.fftfreq(n)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    power = []
    for frame, (x, y) in zip(s.frames, corner):
        cut = frame[y:y + n, x:x + n]
        p = np.abs(np.fft.fft2((cut - cut.mean()) * window)) ** 2
        power.append(sum(np.roll(p, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9)
    noise = s.noise * (window ** 2).sum()
    power = np.array(power) - noise
    q, left = np.hypot(fx, fy), power.mean(0)
    left[(q < cfg["lowest_frequency"]) | (q > cfg["highest_frequency"]) | (fy < 0) | ((fy == 0) & (fx < 0))] = 0
    found, index = [], np.arange(n)
    while len(found) < cfg["fringes"]:
        row, col = np.unravel_index(left.argmax(), left.shape)
        if left[row, col] < 1.5 * noise:
            break
        found.append((row, col))
        left[np.ix_(np.abs(index - row) < 4, np.abs(index - col) < 4)] = 0
    rows, cols = np.array(found, int).reshape(-1, 2).T
    return np.maximum(power[:, rows, cols], noise / 4), fx[rows, cols], fy[rows, cols], noise


def smear_response(fx, fy, cfg: dict, angle: float):
    """Power left in each fringe after smears of growing length along one direction (angle, in radians).

    A smear is modelled as the mean of whole-pixel shifted copies of the image."""
    direction = np.array([np.cos(angle), np.sin(angle)])
    responses = [np.ones(len(fx))]
    for length in np.arange(0.3, cfg["longest_smear_px"], 0.05):
        copies = min(24, int(np.ceil(2 * length)) + 1)
        places = np.floor(np.outer((np.arange(copies) / (copies - 1) - 0.5) * length, direction) + 0.5)
        responses.append(np.abs(np.exp(2j * np.pi * places @ np.stack([fx, fy])).mean(0)) ** 2)
    return np.unique(responses, axis=0)


def misfit(logs, variance, response) -> float:
    """How badly one set of fringes, smeared differently in each frame, describes these frames (sum over frames)."""
    floor = 0.03                                     # a fringe smeared away says nothing
    log_response, usable = np.log(np.maximum(response, floor)), response > floor
    best = np.inf
    for first, seen in zip(log_response, usable):    # the smear of the first frame fixes the unsmeared fringes
        total = 0.0
        for k in range(1, len(logs)):
            off = (logs[k] - logs[0] + first - log_response) ** 2 / (variance[k] + variance[0])
            both = usable & seen
            count = both.sum(1)
            total += np.where(count >= 6, (off * both).sum(1) / np.maximum(count, 1), 1e9).min()
        best = min(best, total)
    return best


def fringe_step(s: Series, cfg: dict) -> dict:
    """How badly smear alone describes the series, how much one step helps, and where that step is."""
    power, fx, fy, noise = fringe_strengths(s, cfg)
    if power.shape[1] < 6:
        return dict(misfit=0.0, contrast=0.0, onset=0)
    logs = np.log(power)
    variance = 2 * noise / 9 / power + (noise / 9 / power) ** 2 + 0.02 ** 2
    count = len(logs)
    # the smear direction is not known: try smear_directions directions and keep the one smear explains best
    best = None
    for angle in np.arange(cfg["smear_directions"]) * np.pi / cfg["smear_directions"]:
        response = smear_response(fx, fy, cfg, angle)
        fit = lambda part, r=response: misfit(logs[part], variance[part], r)
        whole = fit(slice(None)) / (count - 1)
        if best is None or whole < best[0]:
            split = [(fit(slice(k)) + fit(slice(k, None))) / max(count - 2, 1) for k in range(1, count)]
            best = (whole, split, angle)
    whole, split, angle = best
    return dict(misfit=float(np.sqrt(whole)), contrast=float(np.sqrt((whole + 0.3) / (min(split) + 0.3))),
                onset=int(np.argmin(split)) + 1, smear_angle=float(angle))


def fringe_offset(s: Series, stage: dict) -> dict:
    """Distance from the logged place to the nearest fringe match, in readout errors.

    The third largest of the pairs is used, so one bad match cannot decide."""
    error = np.sqrt(2) * stage["readout_error_nm"] / s.pixel_nm
    offsets = {}
    for i, j in combinations(range(len(s.frames)), 2):
        nearest = displacement_peaks(s.frames[i], s.frames[j], s.stage_px[i] - s.stage_px[j], stage["search_px"])[0]
        offsets[i, j] = float(np.hypot(*nearest) / error)
    steps = [offsets[k - 1, k] for k in range(1, len(s.frames))]
    moved = [k for k, v in enumerate(steps, 1) if v > 3]
    return dict(errors=sorted(offsets.values())[-3], onset=moved[0] if moved else int(np.argmax(steps)) + 1)
