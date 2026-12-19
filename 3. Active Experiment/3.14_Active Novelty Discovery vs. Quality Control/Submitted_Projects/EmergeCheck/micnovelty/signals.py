"""Voltage-aligned features for observations and an independent evaluator proxy."""

import numpy as np
from scipy import ndimage


QUALITY_NAMES = (
    "log_span", "roughness", "spike", "flat_steps", "longest_plateau",
    "cycle_disagreement", "baseline_drift", "jump",
)
DRIFT_NAMES = ("same_bias_common_shift", "same_bias_shift_coherence")
NOVELTY_NAMES = ("gap_zero", "gap_negative", "gap_positive", "branch_asymmetry", "cycle_shape")


def _rank_interpolator(x, grid, indices):
    upper = np.clip(np.searchsorted(x, grid, side="right"), 1, len(x) - 1)
    lower = upper - 1
    weight = (grid - x[lower]) / (x[upper] - x[lower])
    return indices[lower], indices[upper], weight


class CycleGeometry:
    """Use complete trough-to-trough loops and align the branches by voltage."""

    def __init__(self, voltage, *, allow_single_peak_cycle=False):
        voltage = np.asarray(voltage, dtype=float)
        if voltage.ndim != 1 or voltage.size < 7 or not np.isfinite(voltage).all():
            raise ValueError("Expected a finite one-dimensional bias waveform")
        self.voltage = voltage.copy()
        rising = np.diff(voltage)
        troughs = np.flatnonzero((rising[:-1] < 0) & (rising[1:] > 0)) + 1
        self.cycles = []
        up, down = [], []
        branches = []
        for start, end in zip(troughs[:-1], troughs[1:]):
            peak = start + np.argmax(voltage[start:end + 1])
            branches.append((np.arange(start, peak + 1), np.arange(end, peak - 1, -1), start, end))
        if not branches and allow_single_peak_cycle and len(troughs) == 1:
            # A positive-to-negative-to-positive trace with a missing terminal point
            # still has two overlapping voltage branches. Keep only measured overlap.
            trough = troughs[0]
            branches.append((np.arange(trough, len(voltage)), np.arange(trough, -1, -1), 0, len(voltage) - 1))
        for i, j, start, end in branches:
            if len(i) < 3 or len(j) < 3:
                continue
            vi, vj = voltage[i], voltage[j]
            if np.any(np.diff(vi) <= 0) or np.any(np.diff(vj) <= 0):
                continue
            low, high = max(vi[0], vj[0]), min(vi[-1], vj[-1])
            if high <= low:
                continue
            grid = np.linspace(low, high, 33)
            up.append(_rank_interpolator(vi, grid, i))
            down.append(_rank_interpolator(vj, grid, j))
            native = vi[(vi >= low) & (vi <= high)]
            self.cycles.append((i, native, _rank_interpolator(vi, native, i),
                                _rank_interpolator(vj, native, j), int(start), int(end)))
        if not self.cycles:
            raise ValueError("The waveform contains no complete monotonic BEPS cycles")
        self.up = tuple(np.stack(part) for part in zip(*up))
        self.down = tuple(np.stack(part) for part in zip(*down))
        self.inside_branch = (rising[:-1] * rising[1:]) > 0

    @staticmethod
    def interpolate(y, interpolation):
        lower, upper, weight = interpolation
        return y[..., lower] * (1.0 - weight) + y[..., upper] * weight

    def features(self, response, *, drift=False):
        """Return dimensionless quality/shape features, or None for invalid data."""
        y = np.asarray(response, dtype=float)
        if y.shape != self.voltage.shape or not np.isfinite(y).all():
            return None
        lo, hi = np.quantile(y, [0.05, 0.95])
        span = max(float(hi - lo), np.finfo(float).eps)
        delta = np.diff(y)
        d2 = np.abs(np.diff(delta)[self.inside_branch]) / span
        reverse = self.interpolate(y, self.down)
        forward = self.interpolate(y, self.up)
        gap = (forward - reverse) / span
        mean_branch = (forward + reverse) / 2
        midpoint = mean_branch[:, 16]
        flat = np.abs(delta) <= max(span * 1e-5, np.finfo(float).eps)
        transitions = np.flatnonzero(np.diff(np.r_[False, flat, False]))
        longest = np.max(transitions[1::2] - transitions[::2], initial=0) / len(flat)
        median_shape = np.median(gap, axis=0)
        cycle_similarity = np.median(np.abs(gap - median_shape))
        quality = np.array([
            np.log(span), np.quantile(d2, 0.9), np.max(d2), np.mean(flat), longest,
            cycle_similarity, abs(midpoint[-1] - midpoint[0]) / span,
            np.max(np.abs(delta)) / span,
        ])
        if drift:
            # Compare like with like: same voltage and sweep direction, one cycle apart.
            # A common-mode shift across both branches can coexist with a plausible loop.
            offsets = np.r_[np.diff(forward, axis=0).ravel(), np.diff(reverse, axis=0).ravel()] / span
            if offsets.size:
                shift = float(np.median(offsets))
                coherence = abs(float(np.mean(np.sign(offsets))))
                drift_features = [abs(shift) * (len(self.cycles) - 1), coherence]
            else:
                drift_features = [0.0, 0.0]
            quality = np.r_[quality, drift_features]
        # No integrated area, oracle percentile, or spatial component is a feature.
        novelty = np.array([
            abs(median_shape[16]), abs(median_shape[8]), abs(median_shape[24]),
            np.median((mean_branch[:, 24] - mean_branch[:, 8]) / span),
            np.median((gap[:, 24] - gap[:, 8])),
        ])
        return np.r_[quality, novelty]

    def opening(self, cube):
        """Evaluator-only opening, integrated on the native voltage grid."""
        values = []
        for _, bias, up, down, start, end in self.cycles:
            gap = np.abs(self.interpolate(cube, up) - self.interpolate(cube, down))
            area = np.trapezoid(gap, x=bias, axis=-1)
            lo, hi = np.quantile(cube[..., start:end + 1], [0.05, 0.95], axis=-1)
            span = np.maximum(hi - lo, np.finfo(float).eps)
            values.append(area / ((bias[-1] - bias[0]) * span))
        return np.stack(values, axis=-1)

    def reference_regions(self, cube):
        opening = self.opening(cube)
        score = np.median(opening, axis=-1)
        threshold = float(np.quantile(score[np.isfinite(score)], 0.97))
        eligible = (score >= threshold) & ((opening >= threshold).mean(axis=-1) >= 0.75)
        return self._connected(eligible), score, threshold

    def switching_reference(self, cube):
        """Independent signed center of two midpoint crossings; missing if ambiguous."""
        forward = self.interpolate(cube, self.up)
        reverse = self.interpolate(cube, self.down)
        both = np.concatenate((forward, reverse), axis=-1)
        min_signal, max_signal = np.quantile(both, [0.05, 0.95], axis=-1)
        midpoint = (min_signal + max_signal) / 2
        centers = []
        for branch in (forward, reverse):
            values = branch - midpoint[..., None]
            low, high = values[..., :-1], values[..., 1:]
            crossing = ((low < 0) & (high >= 0)) | ((low > 0) & (high <= 0))
            count = crossing.sum(axis=-1)
            index = crossing.argmax(axis=-1)
            left = np.take_along_axis(low, index[..., None], axis=-1)[..., 0]
            right = np.take_along_axis(high, index[..., None], axis=-1)[..., 0]
            offset = np.divide(-left, right - left, out=np.zeros_like(left), where=right != left)
            centers.append(np.where(count == 1, (index + offset) / 16 - 1, np.nan))
        signed = (centers[0] + centers[1]) / 2
        reliable = np.isfinite(signed).mean(axis=-1) >= 0.75
        magnitudes = np.where(np.isfinite(signed), np.abs(signed), 0.0)
        score = np.median(magnitudes, axis=-1)
        available = int(np.count_nonzero(reliable))
        if not available:
            return np.zeros(score.shape, dtype=int), {"eligible_pixels": 0, "threshold": None}
        threshold = float(np.quantile(score[reliable], 0.97))
        extreme = (np.mean(signed >= threshold, axis=-1) >= .75) | (
            np.mean(signed <= -threshold, axis=-1) >= .75
        )
        return self._connected(reliable & extreme), {"eligible_pixels": available, "threshold": threshold}

    @staticmethod
    def _connected(eligible):
        components, count = ndimage.label(eligible)
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        kept = np.flatnonzero(sizes[1:] >= 4) + 1
        remap = np.zeros(count + 1, dtype=int)
        remap[kept] = np.arange(1, len(kept) + 1)
        return remap[components]
