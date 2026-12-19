"""Measure the evidence in one series: detector defects, unlogged drift, and what filters cannot explain."""
import warnings
from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter, median_filter

from origin.filters import best_smear, free_filter, low_pass, smear_filter
from origin.frames import Series, correlation_map, displacement_peaks, move
from origin.lattice import fringe_offset, fringe_step


def pairs(frames: int) -> list[tuple[int, int]]:
    return list(combinations(range(frames), 2))


def _robust_sd(x):
    return 1.48 * np.median(np.abs(x - np.median(x))) + 1e-12


def defects(s: Series) -> dict:
    """Defects stay put on the detector while the specimen moves: compare each frame with what the others predict."""
    count, n = s.frames.shape[:2]
    y, x = np.indices((n, n))
    left, seen = np.zeros_like(s.frames), np.zeros(s.frames.shape, bool)
    for k in range(count):
        others = []
        for j in set(range(count)) - {k}:
            dx, dy = s.stage_px[j] - s.stage_px[k]
            outside = (x < dx + 1) | (x > n - 2 + dx) | (y < dy + 1) | (y > n - 2 + dy)
            others.append(np.where(outside, np.nan, move(s.frames[j], dx, dy)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # corners that no other frame shows
            predicted = np.nanmedian(others, 0)
        seen[k] = np.isfinite(predicted)
        left[k] = np.where(seen[k], s.frames[k] - np.nan_to_num(predicted), 0)
    best = dict(column=0.0, pixel=0.0, onset=0)
    for onset in range(count):
        views = seen[onset:].sum(0)
        mean = left[onset:].sum(0) / np.maximum(views, 1)
        mean = mean - median_filter(mean, (1, 5))
        usable = [c for c in range(n) if (views[:, c] > 0).sum() > 40]
        columns = np.array([mean[views[:, c] > 0, c].mean() for c in usable])
        column = np.abs(columns).max() / _robust_sd(columns)
        pixel = mean.max() / _robust_sd(mean[views > 0])
        best["column"], best["pixel"] = max(best["column"], column), max(best["pixel"], pixel)
        if max(column / 12, pixel / 25) > best.get("_s", 0):
            best["_s"], best["onset"] = max(column / 12, pixel / 25), onset
    best.pop("_s", None)
    return best


def unlogged_drift(s: Series, stage: dict, cfg: dict) -> dict:
    """Does a constant extra speed from some frame on line the series up better than the stage log alone?"""
    count, reach = len(s.frames), int(cfg["max_speed_px"] * 4) + 2
    slack = max(1, round(stage["allowed_errors"] * stage["readout_error_nm"] / s.pixel_nm))
    moves = [s.stage_px[0] - s.stage_px[k] for k in range(1, count)]
    maps = [maximum_filter(correlation_map(s.frames[0], f, m, reach), 2 * slack + 1)
            for f, m in zip(s.frames[1:], moves)]
    speeds = np.arange(-cfg["max_speed_px"], cfg["max_speed_px"] + 1e-9, cfg["speed_step_px"])
    vx, vy = (v.ravel() for v in np.meshgrid(speeds, speeds))
    logged = np.mean([m[reach, reach] for m in maps])
    best = dict(gain=0.0, onset=0, speed_nm=[0.0, 0.0])
    for last_good in range(count - 1):
        moved = [np.rint(np.array([vy, vx]) * max(0, k - last_good)).astype(int) + reach for k in range(1, count)]
        score = np.mean([m[row, col] for m, (row, col) in zip(maps, moved)], 0)
        i = int(score.argmax())
        if score[i] - logged > best["gain"] + 1e-9:
            best = dict(gain=float(score[i] - logged), onset=last_good + 1,
                        speed_nm=[float(vx[i] * s.pixel_nm), float(vy[i] * s.pixel_nm)])
    best["explained"] = best["gain"] / max(1 - float(logged), 1e-9)      # share of the mismatch that drift removes
    return best


def changes(s: Series, stage: dict, cfg: dict) -> dict:
    """For every pair of frames: the fraction of the pattern that no filter explains ("free"), and that no smear
    explains ("smear"), after the counting noise is removed. Their similarity is 1 minus that fraction (similarity
    in origin.decide): 1 when one frame, moved and blurred, matches the other perfectly."""
    q = low_pass(s, cfg["keep_below"])
    allowed = 1 + stage["allowed_errors"] * np.sqrt(2) * stage["readout_error_nm"] / s.pixel_nm
    shifts, free, patch, every = [], [], [], pairs(len(s.frames))
    for i, j in every:
        logged = s.stage_px[i] - s.stage_px[j]
        near, *far = displacement_peaks(s.frames[i], s.frames[j], logged, stage["search_px"])
        options = [near if np.hypot(*near) < allowed else np.zeros(2), near, *far]
        fits = [min(free_filter(q.frames[i], q.frames[j], logged + p, q.noise, cfg),
                    free_filter(q.frames[j], q.frames[i], -logged - p, q.noise, cfg)) for p in options]
        best = min(range(len(fits)), key=lambda k: fits[k][0])
        best = best if fits[best][0] < fits[0][0] - 0.04 else 0      # leave the logged position only for a clear gain
        shifts.append(logged + options[best])
        # both frames only noise: nothing differs that a filter could not explain
        free.append(fits[best][0] if np.isfinite(fits[best][0]) else 0.0)
        patch.append(fits[best][1] if np.isfinite(fits[best][1]) else 0.0)
    angles = np.arange(cfg["smear_angles"]) * np.pi / cfg["smear_angles"]
    either = lambda i, j, d, a: min(smear_filter(q.frames[i], q.frames[j], d, a, q.noise, cfg),
                                    smear_filter(q.frames[j], q.frames[i], -d, a, q.noise, cfg))
    total = [sum(np.nan_to_num(either(i, j, d, a), posinf=0.0) for (i, j), d in zip(every, shifts)) for a in angles]
    angle = angles[int(np.argmin(total))]
    smear = [best_smear(q.frames[i], q.frames[j], d, angle, q.noise, cfg)[0] for (i, j), d in zip(every, shifts)]
    return dict(free=[float(v) for v in free], patch=[float(v) for v in patch], smear=[float(v) for v in smear])


def measure(s: Series, cfg: dict) -> dict:
    f = cfg["filters"]
    if f.get("compare", "restored") == "restored":      # each frame restored once, then all pairs compared
        from origin.restore import restored_changes
        similar = restored_changes(s, cfg["stage"], f, f.get("restore_reference", "all"), f.get("restore_rounds", 1))
    elif f["compare"] == "parametric":                  # one named transformation per pair (origin.parametric)
        from origin.parametric import parametric_changes
        similar = parametric_changes(s, cfg["stage"], f)
    else:                                               # "per_pair": a filter fitted for every pair of frames
        similar = changes(s, cfg["stage"], f)
    return dict(case=s.case, defects={k: float(v) for k, v in defects(s).items()},
                drift=unlogged_drift(s, cfg["stage"], cfg["drift"]),
                fringe_step=fringe_step(s, cfg["lattice"]), fringe_offset=fringe_offset(s, cfg["stage"]), **similar)
