"""Autofocus: find the focus setting that gives the sharpest edges, ignoring noise.

WHY the old version failed: it swept 18 focus values and kept the highest "sharpness", but that score counted
noise as detail. On real images, empty static scored 0.18 and a sharp bond pad 0.06, so it chased static.

HOW this one works:
1. `edge_score` counts only detail that shows up twice. See its docstring.
2. The score against focus has one peak, so a coarse sweep brackets it and two finer rounds home in (`autofocus`,
   the agent's tool). Locate uses `focus_target` instead: it starts next to the stage wd, where the in-focus
   setting was in the scored runs, so it brackets the peak with 7 images instead of 11 (see `bracket_search`).
3. If the view has no detail at all, it says so and leaves the focus alone instead of guessing.

It needs something to focus ON, so run it on a target (locate does), not on an empty view.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from microscopy import config, trace
from microscopy.instrument import Instrument
from microscopy.outage import keep_trying

FOCUS_MIN, FOCUS_MAX = 0.0015, 0.04  # control range [m]
EDGE_SIGMA_PX = 2.0  # smoothing along each line before taking the slope


def edge_score(img: np.ndarray) -> tuple[float, float]:
    """(score, significance): how sharp the real edges are, and how sure we are that there are any.

    Split the image into two "twins" made from different scan lines, and multiply their slopes. A real edge has
    the same slope in both, so it adds up. Noise differs between them, so it averages to zero.

    Only left-right slopes are used: charging paints whole rows bright, which looks like a top-bottom edge but
    changes nothing along the row. The cost is that purely horizontal lines are invisible to this score.
    significance = score / its own random error; pure noise gives about 0 +/- 1.
    """
    a = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5))
    a = np.clip(a, lo, hi)  # single hot pixels must not dominate
    # Groups of 4 rows: first 2 to one twin, last 2 to the other. At res 512x384 the server doubles every row,
    # so neighbouring rows can be the same scan line; pairs keep the twins independent. (Not valid below 512.)
    rows = a[: a.shape[0] // 4 * 4].reshape(-1, 4, a.shape[1])
    slopes = [ndimage.gaussian_filter1d(twin.mean(axis=1), EDGE_SIGMA_PX, axis=1, order=1)
              for twin in (rows[:, :2], rows[:, 2:])]
    product = slopes[0] * slopes[1]
    score = float(product.mean())
    independent = product.size / (2 * np.sqrt(np.pi) * EDGE_SIGMA_PX)  # smoothing makes neighbours correlated
    return score, score / max(float(product.std()) / np.sqrt(independent), 1e-12)


def _peak(focuses: list[float], scores: list[float]) -> float:
    """Focus at the peak, calculated from the best reading so far and its two neighbours.

    Pass EVERY reading, not only the last round. Live on photonic, surface charge changed the image between
    rounds, one round went the wrong way, and the search never returned to its better earlier reading.

    Blur grows with the distance from focus, and an edge's score falls as 1 / blur. So 1 / score^2 is a parabola
    in focus; its lowest point is the answer, even when that lies between the readings.

    Readings at the same focus are averaged first. Without that, three readings at one focus (a search can come back
    to a reading's focus) made the fit singular: numpy raised LinAlgError and the whole stage failed.
    """
    f, inverse = np.unique(np.round(np.asarray(focuses, float), 9), return_inverse=True)  # 1 nm: same setting
    s = np.bincount(inverse, weights=np.asarray(scores, float)) / np.bincount(inverse)
    if len(f) < 3:
        return float(f[np.argmax(s)])
    i = int(np.clip(np.argmax(s), 1, len(s) - 2))
    top = float(s.max())
    floor = top * 1e-3  # far from focus the score can be zero or negative
    near = slice(i - 1, i + 2)
    x, y = (f[near] - f[i]) * 1e6, (top / np.maximum(s[near], floor)) ** 2  # um, so the fit is well scaled
    curve, slope, _ = np.polyfit(x, y, 2)
    if curve <= 0:  # no dip: keep the best reading
        return float(f[np.argmax(s)])
    return float(f[i] + np.clip(-slope / (2 * curve), x[0], x[-1]) * 1e-6)


def autofocus(inst: Instrument, span: float = 1e-3, steps: int = 5, refine: int = 2) -> float:
    """Focus on the current view; returns the edge score (public API, used by locate and the agent).

    Tries `steps` values over start +/- span, then `refine` rounds of 3 around the peak, each 4x finer.
    Default: 11 images. Leaves the focus where it was if there is nothing to focus on.
    """
    start = float(keep_trying(inst.readouts, "reading the focus")["focus"])

    def look(f: float) -> tuple[float, float]:
        def set_and_image() -> np.ndarray:
            inst.set(focus=f)
            return inst.acquire()[0]

        img = keep_trying(set_and_image, "focus image")
        score, sure = edge_score(img)
        trace.emit("align", "focus_step", params={"focus": f, "score": score, "significance": sure})
        return score, sure

    centre, half = start, span
    best_sure = -np.inf
    tried: list[float] = []
    scores: list[float] = []
    for round_ in range(refine + 1):
        n = max(steps, 3) if round_ == 0 else 3
        focuses = [float(f) for f in np.clip(np.linspace(centre - half, centre + half, n), FOCUS_MIN, FOCUS_MAX)]
        looks = [look(f) for f in focuses]
        tried += focuses
        scores += [s for s, _ in looks]
        best_sure = max(best_sure, *(sure for _, sure in looks))
        if best_sure < config.FOCUS_MIN_SIGNIFICANCE:
            keep_trying(lambda: inst.set(focus=start), "restoring the focus")
            trace.emit("align", "autofocus", params={"focus": start, "significance": best_sure},
                       why="nothing in view to focus on: left the focus unchanged")
            return 0.0
        centre = _peak(tried, scores)
        half = (focuses[1] - focuses[0]) / 4
    keep_trying(lambda: inst.set(focus=centre), "setting the focus")
    trace.emit("align", "autofocus", params={"focus": centre, "score": max(scores), "start": start},
               why=f"moved {(centre - start) * 1e6:+.0f} um to the sharpest edges")
    return float(max(scores))


Look = Callable[[float], tuple[float, float]]  # focus -> (edge score, significance), one image


def bracket_search(look: Look, centre: float, step: float = config.FOCUS_STEP_M, points: int = config.FOCUS_POINTS,
                   fine: float = config.FOCUS_FINE_M, max_looks: int = config.FOCUS_MAX_LOOKS,
                   end_ratio: float = config.FOCUS_END_RATIO) -> float | None:
    """Best focus near `centre`, or None if no image showed real edges. Needs no instrument: `look` takes the images.

    1. `points` readings `step` apart around `centre`.
    2. Nothing with real edges (significance < FOCUS_MIN_SIGNIFICANCE): one more reading 5 steps either side; still
       nothing: give up (None). On real sweeps the score was significant up to 0.2-0.45 mm from the peak, and every
       recorded locate sweep had it inside the first window, so this is only a safety net (+-0.5 mm, 2 images).
    3. Until the best reading has a reading at most one step away on both sides, look one step past it; and while
       an end reading still scores at least `end_ratio` of the best, look one step past that end. The second rule
       follows a slow slope that frame-to-frame scatter hides from the first (live um-asic-m3-width was in focus
       0.55-0.75 mm above the stage wd; scores fell only 2x over 0.4 mm there, while one frame's score scatters about
       1.5x on real sweeps).
    4. The 1/score^2 parabola (_peak) over the best reading and its neighbours, then one reading `fine` either side
       of that and the parabola again.
    At most `max_looks` images. A focus within fine / 2 of one already read is not read (also at the end of the
    range): two readings a fraction of a micron apart made the parabola through them meaningless (fake ASIC M2
    seed 9: the fine reading landed 0.2 um from a window reading, and the fit moved the focus 56 um off).
    """
    tried: list[float] = []
    scores: list[float] = []
    best_sure = -np.inf

    def at(f: float) -> None:
        nonlocal best_sure
        f = float(np.clip(f, FOCUS_MIN, FOCUS_MAX))
        if len(tried) >= max_looks or any(abs(f - t) < fine / 2 + 1e-9 for t in tried):
            return
        score, sure = look(f)
        tried.append(f)
        scores.append(score)
        best_sure = max(best_sure, sure)

    for k in range(points):
        at(centre + (k - (points - 1) / 2) * step)
    if best_sure < config.FOCUS_MIN_SIGNIFICANCE:
        for k in (-5, 5):
            at(centre + k * step)
        if best_sure < config.FOCUS_MIN_SIGNIFICANCE:
            return None
    while len(tried) < max_looks:
        b = tried[int(np.argmax(scores))]
        below = [t for t in tried if b - 1.5 * step < t < b - 1e-9]
        above = [t for t in tried if b + 1e-9 < t < b + 1.5 * step]
        n = len(tried)
        if not below:
            at(b - step)
        if not above:
            at(b + step)
        if len(tried) == n and end_ratio:
            lo, hi = int(np.argmin(tried)), int(np.argmax(tried))
            top = max(scores)
            if scores[hi] >= end_ratio * top and scores[hi] >= scores[lo]:
                at(tried[hi] + step)
            elif scores[lo] >= end_ratio * top:
                at(tried[lo] - step)
        if len(tried) == n:  # bracketed, or at the end of the range
            break
    v = _peak(tried, scores)
    if fine <= 0:
        return v
    for d in (-fine, fine):
        at(v + d)
    return _peak(tried, scores)


def focus_target(inst: Instrument, focus: float, wd: float | None = None, first: dict | None = None,
                 points: int = config.FOCUS_POINTS, fine: float = config.FOCUS_FINE_M) -> float:
    """locate's focus on its target: returns the best edge score, 0.0 if nothing in view (focus then left alone).

    Searches around wd + FOCUS_WD_OFFSET_M instead of around the current focus. Every scored challenge starts
    0.3-0.65 mm out of focus on purpose, while the in-focus setting sat 0-0.2 mm below the stage wd readout in 14
    of the 16 scored runs of 2026-12-17 (config.FOCUS_WD_OFFSET_M has the numbers). `focus` (the current setting)
    and `wd` come from readouts the caller already has, so this reads nothing. `first`: controls to set together
    with the first focus value (one write instead of two), e.g. the move onto the target. `points`, `fine`: see
    bracket_search (3 and 0 for a quick focus: 3 images when the peak lies within wd -0.2 .. 0 mm).
    Images: 7 when the window holds the peak, at most FOCUS_MAX_LOOKS; writes: one per image + the final setting.
    """
    pending = dict(first or {})

    def look(f: float) -> tuple[float, float]:
        controls = {**pending, "focus": f}

        def set_and_image() -> np.ndarray:
            inst.set(**controls)
            return inst.acquire()[0]

        img = keep_trying(set_and_image, "focus image")
        pending.clear()
        score, sure = edge_score(img)
        scores.append(score)
        trace.emit("align", "focus_step", params={"focus": f, "score": score, "significance": sure})
        return score, sure

    centre = focus if wd is None else wd + config.FOCUS_WD_OFFSET_M
    scores: list[float] = []
    best = bracket_search(look, centre, points=points, fine=fine)
    if best is None:
        keep_trying(lambda: inst.set(focus=focus), "restoring the focus")
        trace.emit("align", "autofocus", params={"focus": focus, "centre": centre, "images": len(scores)},
                   why="nothing in view to focus on: left the focus unchanged")
        return 0.0
    keep_trying(lambda: inst.set(focus=best), "setting the focus")
    trace.emit("align", "autofocus", params={"focus": best, "score": max(scores), "start": focus, "centre": centre,
                                             "images": len(scores)},
               why=f"moved {(best - focus) * 1e6:+.0f} um to the sharpest edges, {len(scores)} images")
    return float(max(scores))


def autostig(inst: Instrument, span: float = 0.5) -> float:
    """Remove the astigmatism that refocusing cannot: returns the stigY setting (8 images). Needs UPRIGHT edges.

    Astigmatism gives different directions a different focus. With upright edges only, stigX just moves the best focus,
    which autofocus handles. stigY smears them diagonally at every focus, so it is searched here: the same peak search
    as focus, because blur grows with the distance from the right setting in the same way. Refocus afterwards.
    """
    start = float(keep_trying(inst.controls, "reading the stigmator")["stigY"])

    def look(v: float) -> tuple[float, float]:
        def set_and_image() -> np.ndarray:
            inst.set(stigY=v)
            return inst.acquire()[0]

        return edge_score(keep_trying(set_and_image, "stigmator image"))

    tried, scores, best_sure = [], [], -np.inf
    centre, half = start, span
    for n in (5, 3):
        for v in (float(v) for v in np.clip(np.linspace(centre - half, centre + half, n), -1, 1)):
            score, sure = look(v)
            tried.append(v)
            scores.append(score)
            best_sure = max(best_sure, sure)
        if best_sure < config.FOCUS_MIN_SIGNIFICANCE:
            centre = start
            break
        centre, half = _peak(tried, scores), span / 5
    keep_trying(lambda: inst.set(stigY=centre), "setting the stigmator")
    trace.emit("align", "autostig", params={"stigY": centre, "start": start, "significance": best_sure})
    return centre
