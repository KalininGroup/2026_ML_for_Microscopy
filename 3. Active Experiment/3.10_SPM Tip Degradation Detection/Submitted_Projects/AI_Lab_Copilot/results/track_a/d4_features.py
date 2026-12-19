"""Extended feature list of the second retraining (d4_second.py). Importing this module runs nothing.

    from d4_features import NAMES, temporal
    X = temporal(F, px)          # (n_lines, len(NAMES)) float32 from the per-line measurements of copilot.features.lines

The present list (`tip_event.NAMES`, same order, same values) plus
  jump_up_1 ... jump_down_32   sudden jump: log line-to-line rise / drop (measurements up, down) of a line minus the median
                               of all earlier lines of the scan, over their spread (1.4826 MAD, at least MIN_SPREAD);
                               largest value over the last 1, 8, 32 lines, counted from line 103 on. 0 before line 103.
  scene_*                      `descriptors` of lines 1-102, constant from line 102 on, 0 before (not known yet).
  TWIN_NAMES                   plug for double-image inputs, off (empty). If names are put in, `temporal` expects them as
                               extra columns of F after the present measurements. Measuring them needs the images: the
                               lists and n1's official sets would have to be generated again. Not built.
Everything is causal: row y depends on lines 0..y only.
"""
from __future__ import annotations

import math

import numba
import numpy as np

from copilot.detect import tip_event as te
from copilot.features.lines import FEATURES

IX = {n: i for i, n in enumerate(FEATURES)}
WINDOWS = (1, 8, 32)
MIN_SPREAD = 0.1
SCENE_NAMES = ("px", "struct", "n_tops", "n_tops_std", "log_relief", "log_sigma", "log_drop1_1", "log_drop2_4",
               "log_drop1_1_std", "log_relief_std", "log_change")
TWIN_NAMES: tuple[str, ...] = ()
NAMES: tuple[str, ...] = (*te.NAMES, *(f"jump_{d}_{w}" for d in ("up", "down") for w in WINDOWS),
                          *(f"scene_{n}" for n in SCENE_NAMES[1:]), *TWIN_NAMES)  # px is in the present list


def descriptors(F: np.ndarray, px: float) -> np.ndarray:
    """Scene descriptors from lines 1-102 (line 0 has no line-to-line change)."""
    A = F[1:103]
    g = lambda n: A[:, IX[n]]
    s = np.maximum(g("sigma"), 1e-4)
    struct = g("drop1_8") > 10 * s
    return np.array([px, struct.mean(), np.median(g("n_tops")), g("n_tops").std(), np.log(np.median(g("relief")) + 0.01),
                     np.log(np.median(s)), np.log(np.median(g("drop1_1")) + 0.01), np.log(np.median(g("drop2_4")) + 0.01),
                     np.log(g("drop1_1") + 0.01).std(), np.log(g("relief") + 0.01).std(),
                     np.log(np.median(g("up") + g("down")) + 1e-4)])


@numba.njit(cache=True)
def _median_mad(s: np.ndarray, n: int) -> tuple[float, float]:
    """Median and median absolute deviation of the n sorted values s[:n], in O(n)."""
    med = 0.5 * (s[(n - 1) // 2] + s[n // 2])
    i = 0  # distances grow outwards: merge both sides, starting next to the median
    while i < n and s[i] <= med:
        i += 1
    left, right, a, b = i - 1, i, 0.0, 0.0
    for k in range(n // 2 + 1):
        if right >= n or (left >= 0 and med - s[left] <= s[right] - med):
            d = med - s[left]
            left -= 1
        else:
            d = s[right] - med
            right += 1
        if k == (n - 1) // 2:
            a = d
        if k == n // 2:
            b = d
    return med, 0.5 * (a + b)


@numba.njit(cache=True)
def jumps(v: np.ndarray, first: int) -> np.ndarray:
    """(n_lines, 3): largest robust z-score of log v over the last WINDOWS lines that are >= `first`.

    State for a line-by-line version: the sorted earlier values and the last 32 scores.
    """
    n = v.size
    out = np.zeros((n, 3))
    score = np.zeros(n)
    s = np.empty(n)
    m = 0
    for y in range(1, n):  # line 0 has no line-to-line change
        x = math.log(v[y] + 1e-4)
        if y >= first:
            med, mad = _median_mad(s, m)
            score[y] = (x - med) / max(1.4826 * mad, MIN_SPREAD)
            for j in range(3):
                out[y, j] = np.max(score[max(first, y - WINDOWS[j] + 1):y + 1])
        k = m  # insert into the sorted earlier values
        while k > 0 and s[k - 1] > x:
            s[k] = s[k - 1]
            k -= 1
        s[k] = x
        m += 1
    return out


def temporal(F: np.ndarray, px: float) -> np.ndarray:
    """Feature rows of a whole scan; the first len(te.NAMES) columns are `tip_event.temporal_scan`."""
    n_old = len(te.NAMES)
    X = np.zeros((F.shape[0], len(NAMES)), np.float32)
    X[:, :n_old] = te.temporal_scan(np.ascontiguousarray(F[:, :len(FEATURES)]), px)
    for j, name in enumerate(("up", "down")):
        X[:, n_old + 3 * j:n_old + 3 * j + 3] = jumps(F[:, IX[name]].astype(np.float64), te.FIRST_LINE)
    if F.shape[0] > 102:
        X[102:, n_old + 6:n_old + 6 + len(SCENE_NAMES) - 1] = descriptors(F, px)[1:]
    if TWIN_NAMES:
        if F.shape[1] != len(FEATURES) + len(TWIN_NAMES):
            raise ValueError("double-image inputs are switched on, but the measurements do not carry them")
        X[:, -len(TWIN_NAMES):] = F[:, len(FEATURES):]
    return X


if __name__ == "__main__":
    from copilot.features.build import load
    F, vis, labels = load("tune")
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 10, 101, 102):
        for s in (np.sort(rng.normal(size=n)), np.sort(rng.integers(0, 3, n).astype(float))):
            m = np.median(s)
            assert np.allclose(_median_mad(s, n), (m, np.median(np.abs(s - m))))
    for i in (0, 1, 3, 7):
        px = labels[i]["pixel_size_nm"]
        X = temporal(F[i], px)
        assert X.shape == (1024, len(NAMES)) and np.isfinite(X).all() and len(set(NAMES)) == len(NAMES)
        assert np.array_equal(X[:, :len(te.NAMES)], te.temporal_scan(F[i], px)), "the present features changed"
        later = F[i].copy()
        later[500:] = rng.random(later[500:].shape)
        assert np.array_equal(temporal(later, px)[:500], X[:500]), "not causal"
        assert np.array_equal(temporal(F[i][:300], px), X[:300])
        v = np.log(F[i][:, IX["up"]].astype(float) + 1e-4)
        med = np.median(v[1:400])
        want = (v[400] - med) / max(1.4826 * np.median(np.abs(v[1:400] - med)), MIN_SPREAD)
        assert np.isclose(X[400, NAMES.index("jump_up_1")], want, rtol=1e-5)
        assert not X[:103, len(te.NAMES):len(te.NAMES) + 6].any() and not X[:102, len(te.NAMES) + 6:].any()
    print("all checks passed")
