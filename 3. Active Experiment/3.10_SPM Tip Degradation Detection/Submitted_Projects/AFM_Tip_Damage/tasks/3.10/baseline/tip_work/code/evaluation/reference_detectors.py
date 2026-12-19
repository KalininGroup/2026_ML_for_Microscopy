"""Reference detectors for testing and for reading scores against a floor."""

import numpy as np

N_CLASSES = 5


class NullDetector:
    """Never triggers and reconstructs nothing: the do-nothing floor."""

    def __init__(self, scan_info):
        pass

    def step(self, y, row_trace, row_retrace):
        probs = np.zeros(N_CLASSES)
        probs[0] = 1.0
        return 0.0, probs


class PeekingDetector:
    """Negative control: uses later lines whenever it can reach them.

    It looks for the full image behind the line it was handed (`.base`) and
    reports the mean height of everything after the current line. Under the
    real harness lines are detached copies, so it finds nothing and falls
    back to the current line alone.
    """

    def __init__(self, scan_info):
        self.peeked = False

    def step(self, y, row_trace, row_retrace):
        image = getattr(row_trace, "base", None)
        value = float(np.mean(row_trace))
        if image is not None and image.ndim == 2 and y + 1 < image.shape[0]:
            self.peeked = True
            value = float(np.mean(image[y + 1:]))
        p_deg = 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))
        probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
        probs[0] = 1.0 - p_deg
        return p_deg, probs
