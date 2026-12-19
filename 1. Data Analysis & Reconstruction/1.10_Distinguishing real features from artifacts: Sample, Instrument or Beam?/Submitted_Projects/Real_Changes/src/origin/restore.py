"""Idea A: undo each frame's own harmless changes once, then compare the restored frames all-to-all.

For every frame k (after undoing the logged stage move) one small filter is fitted that turns frame k into a
reference: the mean of the other frames, or of its previous and following frame. Each frame is then replaced by its
filtered self (one round by default; more rounds rebuild the reference from the restored frames). Every pair of
restored frames is then compared with one fixed measure, with no filter fitted per pair:

    unexplained = (variance of the difference - noise of both) / (pattern of the two frames), clipped to 0..1

Two restorations give the two lists the rules read, as in origin.evidence.changes:
"free" restores with any 11 x 11 filter (focus, astigmatism, smear, gain), "smear" with a filter along one line
only (holder smear), so that a focus or astigmatism step still shows up there.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from origin.evidence import pairs
from origin.filters import low_pass
from origin.frames import Series, displacement_peaks, move


def _common(s: Series, shifts: np.ndarray, reach: int) -> tuple[slice, slice]:
    """The part of frame 0's grid that every frame shows, with room for the filter."""
    n = s.frames.shape[-1]
    lo = np.ceil(np.maximum(shifts.max(0), 0)).astype(int) + reach + 1       # (x, y)
    hi = n - np.ceil(np.maximum(-shifts.min(0), 0)).astype(int) - reach - 1
    return slice(lo[1], hi[1]), slice(lo[0], hi[0])


def _sources(frame, shift, cut, offsets) -> np.ndarray:
    """The frame moved onto frame 0's grid, then by every filter offset: one column per filter weight."""
    return np.stack([move(frame, *(shift + o))[cut].ravel() for o in offsets], 1)


def _fit(X, y, noise, ridge, unit_gain):
    """Ridge least squares as in origin.filters._unexplained: weights that turn the columns of X into y."""
    Xc, yc = X - X.mean(0), y - y.mean()
    A, b = Xc.T @ Xc, Xc.T @ yc
    A[np.diag_indices(len(A))] += noise * len(y) + ridge * np.trace(A) / len(A)
    w = np.linalg.solve(A, b)
    if unit_gain:
        g = np.linalg.solve(A, np.ones(len(b)))
        w += g * (1 - w.sum()) / g.sum()
    return w


def _reference(restored: np.ndarray, k: int, target: str) -> np.ndarray:
    others = [j for j in range(len(restored)) if j != k and (target == "all" or abs(j - k) == 1)]
    return restored[others].mean(0)


def restore(sources: list[np.ndarray], noise: float, ridge: float, unit_gain: bool, target: str, rounds: int):
    """Restored frames (pixels x frames) and the noise variance each still carries."""
    restored = np.stack([X[:, X.shape[1] // 2] for X in sources])      # the centre column: the frame itself
    weights = [np.eye(X.shape[1])[X.shape[1] // 2] for X in sources]
    for _ in range(rounds):
        weights = [_fit(X, _reference(restored, k, target), noise, ridge, unit_gain) for k, X in enumerate(sources)]
        restored = np.stack([X @ w for X, w in zip(sources, weights)])
    return restored, np.array([noise * (w ** 2).sum() for w in weights])


def compare(restored, noise_left, shape, patch_px) -> tuple[list[float], list[float]]:
    """For every pair: the share of the pattern that differs, noise removed, over the whole frame and in the worst
    patch. No filter is fitted per pair."""
    signal = np.array([r.var() for r in restored]) - noise_left
    everywhere, worst = [], []
    for i, j in pairs(len(restored)):
        d = (restored[i] - restored[i].mean()) - (restored[j] - restored[j].mean())
        pattern = max((signal[i] + signal[j]) / 2, 1e-12)
        if pattern < 5 * (noise_left[i] + noise_left[j]) * np.sqrt(2 / d.size):
            everywhere.append(0.0)       # both frames only noise: nothing to explain (as in changes)
            worst.append(0.0)
            continue
        share = lambda v, i=i, j=j, p=pattern: float(np.clip((v - noise_left[i] - noise_left[j]) / p, 0, 1))
        everywhere.append(share(d.var()))
        worst.append(share(gaussian_filter(d.reshape(shape) ** 2, patch_px, mode="reflect").max()))
    return everywhere, worst


def _line_shifts(s: Series, q: Series, stage: dict, reach: int) -> np.ndarray:
    """Logged stage move of every frame onto frame 0, plus the small correction the image itself asks for
    (the nearest correlation peak, kept only within the stage readout error, as in changes)."""
    allowed = 1 + stage["allowed_errors"] * np.sqrt(2) * stage["readout_error_nm"] / s.pixel_nm
    shifts = [np.zeros(2)]
    for k in range(1, len(s.frames)):
        logged = s.stage_px[k] - s.stage_px[0]
        near = displacement_peaks(q.frames[k], q.frames[0], logged, stage["search_px"])[0]
        shifts.append(logged + (near if np.hypot(*near) < allowed else 0))
    return np.array(shifts)


def restored_frames(s: Series, stage: dict, cfg: dict, target: str = "all", rounds: int = 1):
    """The frames lined up by the stage log (recorded), the same frames restored, their shape, and the noise
    each restored frame still carries. Also used for the pictures in the video."""
    q = low_pass(s, cfg["keep_below"])
    R = cfg["free_reach_px"]
    shifts = _line_shifts(s, q, stage, R)
    cut = _common(s, shifts, R)
    shape = (cut[0].stop - cut[0].start, cut[1].stop - cut[1].start)
    grid = [np.array([u, v]) for v in range(-R, R + 1) for u in range(-R, R + 1)]
    sources = [_sources(f, d, cut, grid) for f, d in zip(q.frames, shifts)]
    restored, left = restore(sources, q.noise, cfg["ridge"], False, target, rounds)
    recorded = np.stack([X[:, X.shape[1] // 2] for X in sources])
    return recorded, restored, shape, left


def fitted_filters(s: Series, stage: dict, cfg: dict, target: str = "all") -> np.ndarray:
    """The filter fitted to every frame in the first round (frames x size x size), for pictures."""
    q = low_pass(s, cfg["keep_below"])
    R = cfg["free_reach_px"]
    shifts = _line_shifts(s, q, stage, R)
    cut = _common(s, shifts, R)
    grid = [np.array([u, v]) for v in range(-R, R + 1) for u in range(-R, R + 1)]
    sources = [_sources(f, d, cut, grid) for f, d in zip(q.frames, shifts)]
    recorded = np.stack([X[:, X.shape[1] // 2] for X in sources])
    weights = [_fit(X, _reference(recorded, k, target), q.noise, cfg["ridge"], False) for k, X in enumerate(sources)]
    return np.stack([w.reshape(2 * R + 1, 2 * R + 1) for w in weights])


def restored_changes(s: Series, stage: dict, cfg: dict, target: str = "all", rounds: int = 1) -> dict:
    """free, patch and smear for every pair of frames, from frames restored once each (see the module text)."""
    q = low_pass(s, cfg["keep_below"])
    R = cfg["free_reach_px"]
    shifts = _line_shifts(s, q, stage, R)
    cut = _common(s, shifts, R)
    _, restored, shape, left = restored_frames(s, stage, cfg, target, rounds)
    free, patch = compare(restored, left, shape, cfg["patch_px"])

    S = cfg["smear_reach_px"]
    best = None
    for angle in np.arange(cfg["smear_angles"]) * np.pi / cfg["smear_angles"]:
        line = [t * np.array([np.cos(angle), np.sin(angle)]) for t in range(-S, S + 1)]
        smeared, left = restore([_sources(f, d, cut, line) for f, d in zip(q.frames, shifts)], q.noise,
                                cfg["ridge"], True, target, rounds)
        smear, _ = compare(smeared, left, shape, cfg["patch_px"])
        if best is None or sum(smear) < sum(best):
            best = smear
    return dict(free=free, patch=patch, smear=best)
