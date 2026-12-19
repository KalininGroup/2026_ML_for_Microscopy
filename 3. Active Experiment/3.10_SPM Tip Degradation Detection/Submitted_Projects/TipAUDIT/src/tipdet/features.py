"""Per-line "health signals". Strictly causal.

LineFeatures.step(row_trace, row_retrace) turns one scan line into a fixed vector of
numbers (FEATURE_NAMES). It may remember earlier lines, never later ones.

What each group is meant to catch:

  tr_*        trace vs retrace disagreement (feedback tails on steep edges)
  grad_*      steepest slopes at 1, 2, 4, 8 px scale     -> a blunt tip rounds edges
  convex_*    sharpest peaks (tops can't be sharper than the tip apex)
  concave_*   sharpest valleys (stay sharp or get sharper under a blunt tip)
  curv_asym_* convex minus concave: scene-independent hint of tip size
  grad_asym   up-slopes vs down-slopes: lopsided tips (debris, second apex)
  band_*      power in octave bands of spatial frequency (fine detail lost?)
  slope_frac  share of the line that is on a slope (blunt tips stretch edges)
  flat_frac   share of the line that is flat and high (plateau / chisel apex)
  coverage, relief, skew   height distribution of the line
  line_change, line_corr   difference from / similarity to the previous line
  offset_jump height step between consecutive lines
  step_signed sudden one-sided height change against the previous line
  innov_*     "innovation": this line minus the straight-line prediction from the two
              lines before it (z[y] - 2 z[y-1] + z[y-2]). The scene changes smoothly
              from line to line, a tip that just changed does not. A changed tip can
              only ADD height, so the signed versions look for a positive surge;
              the *_edges versions look for it where the previous line had edges.
  acf_*       repeated copies of edges along the line (ghosts from a second apex)
  xline_*     repeated copies of an earlier line (ghosts displaced down the scan)
  noise       pixel noise level
"""

from collections import deque

import numpy as np

EPS = 1e-6
SCALES = (1, 2, 4, 8)
N_BANDS = 5
ACF_MAX_LAG = 48      # px
ACF_MIN_LAG = 3
XLINE_MAX_LAG = 40    # lines
XLINE_MIN_LAG = 2
REFERENCE_GUARD = 10  # most recent lines kept out of the running ACF reference

FEATURE_NAMES = (
    ["tr_rms", "tr_p99", "noise"]
    + [f"grad_p99_s{s}" for s in SCALES]
    + [f"convex_p99_s{s}" for s in SCALES]
    + [f"concave_p99_s{s}" for s in SCALES]
    + [f"curv_asym_s{s}" for s in SCALES]
    + ["grad_asym"]
    + [f"band_{b}" for b in range(N_BANDS)]
    + ["slope_frac", "flat_frac", "coverage", "relief", "skew",
       "line_change", "line_corr", "offset_jump", "step_signed",
       "innov_rms", "innov_signed", "innov_frac", "innov_fsigned",
       "innov_signed_edges", "innov_at_edges",
       "acf_side", "acf_side_vs_ref", "xline_side", "xline_side_vs_ref"]
)


def _box(z, width):
    """Moving average of `width` samples (valid part only)."""
    if width == 1:
        return z
    total = np.cumsum(np.concatenate([[0.0], z]))
    return (total[width:] - total[:-width]) / width


def _log_p99(values):
    return float(np.log(np.percentile(values, 99.0) + EPS))


def _unit(v):
    v = v - v.mean()
    return v / (np.sqrt(np.sum(v * v)) + EPS)


class LineFeatures:
    """Stateful, causal feature extractor for one scan."""

    def __init__(self, n_columns=1024):
        self.n = int(n_columns)
        self.x = np.linspace(-1.0, 1.0, self.n)
        # Quadratic detrend as a fixed linear map: residual = z - basis @ (pinv @ z)
        basis = np.stack([np.ones(self.n), self.x, self.x ** 2], axis=1)
        self._basis, self._pinv = basis, np.linalg.pinv(basis)
        self._window = np.hanning(self.n)
        freqs = np.fft.rfftfreq(self.n)  # cycles per px, 0 .. 0.5
        edges = 0.5 / 2.0 ** np.arange(N_BANDS + 1)  # 0.5, 0.25, ...
        self._bands = [(freqs > edges[b + 1]) & (freqs <= edges[b]) for b in range(N_BANDS)]
        self._nfft = 2 * self.n
        self.previous = None                 # previous combined line
        self.previous2 = None                # the one before that
        self.previous_mean = None
        self.previous_edges = None           # where the previous line was sloped
        self.gradients = deque(maxlen=XLINE_MAX_LAG)       # unit-norm gradients of earlier lines
        self.acf_history = deque(maxlen=REFERENCE_GUARD)   # recent profiles, not yet in reference
        self.acf_sum = np.zeros(ACF_MAX_LAG + 1)
        self.acf_count = 0
        self.xline_history = deque(maxlen=REFERENCE_GUARD)
        self.xline_sum = np.zeros(XLINE_MAX_LAG + 1)
        self.xline_count = np.zeros(XLINE_MAX_LAG + 1)

    def step(self, row_trace, row_retrace):
        trace = np.asarray(row_trace, dtype=np.float64)
        retrace = np.asarray(row_retrace, dtype=np.float64)
        out = {}

        # --- trace vs retrace ------------------------------------------------
        difference = trace - retrace
        offset = np.median(difference)
        difference = difference - offset
        out["tr_rms"] = float(np.log(np.sqrt(np.mean(difference ** 2)) + EPS))
        out["tr_p99"] = _log_p99(np.abs(difference))
        sigma = 1.4826 * np.median(np.abs(difference)) / np.sqrt(2.0) + EPS  # per-pixel noise
        out["noise"] = float(np.log(sigma))

        # Contact profile: pointwise minimum drops the feedback tail of either direction.
        z = np.minimum(trace, retrace + offset)
        mean_line = 0.5 * (trace + retrace + offset)

        # --- slopes and curvature at several scales ---------------------------
        for s in SCALES:
            smooth = _box(z, s)
            g = smooth[s:] - smooth[:-s]
            c = g[s:] - g[:-s]
            out[f"grad_p99_s{s}"] = _log_p99(np.abs(g))
            convex = _log_p99(np.maximum(-c, 0.0))
            concave = _log_p99(np.maximum(c, 0.0))
            out[f"convex_p99_s{s}"] = convex
            out[f"concave_p99_s{s}"] = concave
            out[f"curv_asym_s{s}"] = convex - concave
        g1 = np.diff(z)
        out["grad_asym"] = _log_p99(np.maximum(g1, 0.0)) - _log_p99(np.maximum(-g1, 0.0))

        # --- spectrum ----------------------------------------------------------
        flat = z - self._basis @ (self._pinv @ z)
        power = np.abs(np.fft.rfft(flat * self._window)) ** 2
        for b, mask in enumerate(self._bands):
            out[f"band_{b}"] = float(np.log(power[mask].mean() + EPS))

        # --- shape of the line --------------------------------------------------
        smooth2 = _box(z, 2)
        g2 = smooth2[2:] - smooth2[:-2]
        sloped = np.abs(g2) > 4.0 * sigma
        out["slope_frac"] = float(sloped.mean())
        low, high = np.percentile(flat, [1.0, 99.0])
        relief = high - low
        out["relief"] = float(np.log(relief + EPS))
        middle = 0.5 * (low + high)
        out["coverage"] = float(np.mean(flat > middle))
        out["flat_frac"] = float(np.mean(~sloped & (flat[1:-2] > middle)))
        spread = flat.std() + EPS
        out["skew"] = float(np.mean(((flat - flat.mean()) / spread) ** 3))

        # --- against the previous lines -------------------------------------------
        unit_g = _unit(g1)
        for name in ("step_signed", "innov_signed", "innov_frac", "innov_fsigned",
                     "innov_signed_edges", "innov_at_edges"):
            out[name] = 0.0
        out["innov_rms"] = float(np.log(EPS))
        if self.previous is None:
            out["line_change"] = float(np.log(EPS))
            out["line_corr"] = 1.0
            out["offset_jump"] = 0.0
        else:
            change = z - self.previous
            change = change - np.median(change)
            out["line_change"] = float(np.log(np.sqrt(np.mean(change ** 2)) + EPS))
            out["step_signed"] = float(change.mean() / sigma)
            out["line_corr"] = float(unit_g @ self.gradients[-1])
            out["offset_jump"] = float(np.median(mean_line - self.previous_mean))
            if self.previous2 is not None:
                innovation = z - 2.0 * self.previous + self.previous2
                innovation = innovation - np.median(innovation)
                limit = 4.0 * np.sqrt(6.0) * sigma  # noise of a 3-line combination
                up, down = innovation > limit, innovation < -limit
                out["innov_rms"] = float(np.log(np.sqrt(np.mean(innovation ** 2)) + EPS))
                out["innov_signed"] = float(innovation.mean() / sigma)
                out["innov_frac"] = float(np.mean(up | down))
                out["innov_fsigned"] = float(up.mean() - down.mean())
                edges = self.previous_edges
                if edges.any():
                    out["innov_signed_edges"] = float(innovation[edges].mean() / sigma)
                positive = np.maximum(innovation, 0.0)
                total = positive.sum()
                if total > limit:
                    out["innov_at_edges"] = float(positive[edges].sum() / total)
        # Edge map of this line for the next one: sloped pixels, widened by 3 px.
        edge = np.zeros(self.n, dtype=bool)
        edge[1:-2] = sloped
        self.previous_edges = np.convolve(edge, np.ones(7), mode="same") > 0
        self.previous2 = self.previous
        self.previous, self.previous_mean = z, mean_line

        # --- ghosts along the line: autocorrelation of the slope ------------------
        spectrum = np.fft.rfft(unit_g, self._nfft)
        acf = np.fft.irfft(np.abs(spectrum) ** 2, self._nfft)[:ACF_MAX_LAG + 1]
        out["acf_side"] = float(acf[ACF_MIN_LAG:].max())
        if self.acf_count:
            reference = self.acf_sum / self.acf_count
            out["acf_side_vs_ref"] = float((acf - reference)[ACF_MIN_LAG:].max())
        else:
            out["acf_side_vs_ref"] = 0.0
        if len(self.acf_history) == self.acf_history.maxlen:
            self.acf_sum += self.acf_history[0]
            self.acf_count += 1
        self.acf_history.append(acf)

        # --- ghosts down the scan: similarity to earlier lines ---------------------
        xline = np.zeros(XLINE_MAX_LAG + 1)
        have = len(self.gradients)
        for lag in range(1, have + 1):
            xline[lag] = unit_g @ self.gradients[-lag]
        if have >= XLINE_MIN_LAG:
            # How much more this line resembles an older line than the one before it.
            out["xline_side"] = float(xline[XLINE_MIN_LAG:have + 1].max() - xline[1])
        else:
            out["xline_side"] = 0.0
        counted = self.xline_count > 0
        if counted[XLINE_MIN_LAG:].any() and have >= XLINE_MIN_LAG:
            reference = np.where(counted, self.xline_sum / np.maximum(self.xline_count, 1), xline)
            out["xline_side_vs_ref"] = float((xline - reference)[XLINE_MIN_LAG:have + 1].max())
        else:
            out["xline_side_vs_ref"] = 0.0
        if len(self.xline_history) == self.xline_history.maxlen:
            old, old_have = self.xline_history[0]
            self.xline_sum[:old_have + 1] += old[:old_have + 1]
            self.xline_count[1:old_have + 1] += 1
        self.xline_history.append((xline, have))
        self.gradients.append(unit_g)

        return np.array([out[name] for name in FEATURE_NAMES], dtype=np.float64)


def scan_features(trace, retrace):
    """Feature matrix (n_lines, n_features) of one scan, built line by line."""
    extractor = LineFeatures(trace.shape[1])
    return np.array([extractor.step(a, b) for a, b in zip(trace, retrace)])
