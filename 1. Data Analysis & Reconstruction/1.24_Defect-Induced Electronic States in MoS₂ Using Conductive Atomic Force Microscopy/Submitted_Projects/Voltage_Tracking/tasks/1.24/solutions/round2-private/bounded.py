"""Learn a spatial template per recurring site, then fit shared translations.

All indices use native Igor axis order. The predictor receives current trace
only. A recurring spatial column can contain several disconnected segments.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import detect
from motion import observe, screen


def score_maps(trace, peaks, strength, drift, centers):
    """Match the most representative observed shape, independent of polarity."""
    features = [gaussian_filter(a, 3) - gaussian_filter(a, 15) for a in trace]
    scores = {}
    for k in np.flatnonzero(np.isfinite(centers[:, 0])):
        idx = np.flatnonzero(strength[:, k])
        if len(idx) < 4:
            continue
        patches = np.array([
            cv2.getRectSubPix(features[i], (25, 25), tuple(peaks[i, k, ::-1]))
            * np.sign(strength[i, k]) for i in idx
        ])
        similarity = np.corrcoef(patches.reshape(len(patches), -1))
        ref = patches[np.median(similarity, axis=1).argmax()].astype(np.float32)
        for i in idx:
            anchor = tuple((centers[k] + drift[i])[::-1])
            window = cv2.getRectSubPix(features[i], (37, 37), anchor)
            corr = cv2.matchTemplate(window, ref, cv2.TM_CCOEFF_NORMED)
            scores[i, k] = corr * np.sign(strength[i, k])
    return scores


def fit_path(scores, drift, centers, observations):
    """Find a smooth common translation over each uninterrupted scan run."""
    grid = np.mgrid[-6:7, -6:7].transpose(1, 2, 0)
    states = grid[np.sum(grid**2, axis=2) <= 16]
    times = np.array(sorted({i for i, k in scores}), dtype=int)
    for indices in np.split(times, 1 + np.flatnonzero(np.diff(times) > 1)):
        if not len(indices):
            continue
        back = []
        for j, t in enumerate(indices):
            maps = [val for (i, k), val in scores.items() if i == t]
            value = np.mean(maps, axis=0)[tuple((states + 6).T)]
            value = value - .002 * np.sum(states**2, axis=-1)
            # Intersect feasible displacement disks BEFORE choosing the path.
            # The initial robust shift is feasible for every screened pair.
            for i, k in scores:
                if i == t:
                    offset = states + drift[i] + centers[k] - observations[i, k]
                    value[np.sum(offset**2, axis=1) > 16] = -np.inf
            if j:
                delta = states[:, None] - states[None] + drift[t-1] - drift[t]
                cost = score[:, None] - .012 * np.sum(delta**2, axis=-1)
                back.append(cost.argmax(0))
                value += cost.max(0)
            score = value
        winner = score.argmax()
        for t in indices[::-1]:
            drift[t] += states[winner]
            if back:
                winner = back.pop()[winner]


def predict(trace):
    pos, z, drift, why, centers = observe(trace)
    screen(pos, z, drift, why, centers)
    observations = pos.copy()
    scores = score_maps(trace, pos, z, drift, centers)
    fit_path(scores, drift, centers, observations)
    for i, k in scores:
        pos[i, k] = centers[k] + drift[i]
    screen(pos, z, drift, why, centers)

    # A displacement cannot manufacture support at a predicted location.
    for i in np.flatnonzero(np.any(z != 0, axis=1)):
        candidates, _ = detect._detect(trace[i])
        for k in np.flatnonzero(z[i]):
            loc = observations[i, k]
            ambiguous = any(5 < np.linalg.norm(point - loc) <= 14
                            and snr >= .8 * abs(z[i, k]) and sign * z[i, k] > 0
                            for point, snr, sign, width in candidates)
            if ambiguous or np.linalg.norm(pos[i, k] - loc) > 4:
                j = i // 2
                why[j, k] = 'competing peak' if ambiguous else 'unsupported refit'
                pos[2*j:2*j+2, k] = np.nan
                z[2*j:2*j+2, k] = 0
    # A singleton or a short, unregistered feature cannot justify a map warp.
    both = (z[::2] != 0) & (z[1::2] != 0)
    supported = np.any(both & np.isfinite(centers[:, 0]), axis=1)
    drift[~supported.repeat(2)] = np.nan
    return pos, z, drift, why
