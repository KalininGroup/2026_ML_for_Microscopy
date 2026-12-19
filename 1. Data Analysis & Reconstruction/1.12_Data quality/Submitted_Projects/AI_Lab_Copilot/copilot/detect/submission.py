"""The detector of the official table: the tip alarm, and track T's network for the reconstruction after the scan.

    conda run -n microhack python -m copilot.detect.submission                    # official val at the model's own level
    conda run -n microhack python -m copilot.official.scoring copilot.detect.submission:SubmissionDetector val   # organisers' convention

The alarm is `TipEventDetector`; only the probability handed to the harness is rescaled (`rescale`), so that the model's level becomes
0.5, the default of the organisers' `blind_submit.py`. The alarm line of every scan stays the same. `finalize` splits the scan at the alarm line and asks the network for the tip of each
block after it (`copilot.learned.tip_map.block_estimate`); the radius and the eroded surface follow from that. Needs torch (CPU).

Two things to know when reading the radius and the surface: the network looks at 128 lines, so its estimate for the first block after
the alarm also sees up to 127 lines from before it; and a false alarm on an undamaged scan gives the network's tip for the rest of
that scan, not the nominal 2 nm. Scans without an alarm keep the nominal tip.
"""
import math

import numpy as np

from copilot.detect.tip_event import TipEventDetector

LEVEL = 0.5                               # alarm level of the rescaled probability
BELOW = math.nextafter(LEVEL, 0.0)


def rescale(p: float, tau: float) -> float:
    """p in [0, 1] with alarm level tau -> a probability with level LEVEL; never falls with p, and >= LEVEL exactly when p >= tau."""
    if p >= tau:
        return min(LEVEL + (1.0 - LEVEL) * (p - tau) / (1.0 - tau), 1.0)
    return min(LEVEL * p / tau, BELOW)


def _network(trace, retrace, split: int, pixel_size_nm: float) -> dict:
    from copilot.detect.segment_tip import reconstruct
    from copilot.learned.tip_map import block_estimate
    return reconstruct(trace, retrace, split, pixel_size_nm, block_estimate)


class SubmissionDetector(TipEventDetector):
    """`TipEventDetector` with the default model and level, reconstruction by the network."""

    def __init__(self, scan_info: dict) -> None:
        super().__init__(scan_info, reconstruct=_network)

    def step(self, y: int, row_trace: np.ndarray, row_retrace: np.ndarray) -> tuple[float, np.ndarray]:
        """(rescaled p_deg, class_probs) after line y; the class probabilities are those of `TipEventDetector`, not rescaled."""
        p, probs = super().step(y, row_trace, row_retrace)
        return rescale(p, self.tau), probs


if __name__ == "__main__":
    from copilot.detect.tip_event import TAU
    from copilot.official.scoring import score, summary

    # the level itself, its neighbours and a grid: same side of the level before and after, and the order is kept
    grid = np.unique(np.r_[0.0, np.nextafter(TAU, 0), TAU, np.nextafter(TAU, 1), 1.0, np.linspace(0, 1, 100001)])
    q = np.array([rescale(float(p), TAU) for p in grid])
    assert np.array_equal(q >= LEVEL, grid >= TAU) and np.all(np.diff(q) >= 0) and q[0] == 0 and q[-1] == 1
    assert rescale(TAU, TAU) == LEVEL

    # 5 workers: the network uses 4 threads in each
    print(summary(score("copilot.detect.submission:SubmissionDetector", "val", tau=LEVEL, workers=5)))
