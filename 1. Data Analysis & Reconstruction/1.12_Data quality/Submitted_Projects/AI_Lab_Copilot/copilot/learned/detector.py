"""Track T: the tip network as an official 3.10 detector, to test it in the harness with the replay audit.

    conda run -n microhack python -m copilot.learned.detector             # self-check: two val scans, audit on
    conda run -n microhack python -m copilot.learned.detector val [n]     # score val (n scans, default all)

Model and call interval are constructor arguments. The harness creates a detector from scan_info alone, so another
model or interval is scored through a subclass that sets the class attributes `checkpoint` / `every`.

Not a replacement for track A's detector (`copilot.detect.tip_event`): it exists to show that the network passes
the replay audit and to give a first number in the official measures. Per line: from line CONTEXT - 1 on, every
EVERY-th line, `TipEstimator.run` on the newest CONTEXT lines (both halves, fixed batch of 2); the score is the
network's probability that the newest line is not clean (1 - p(clean)) of the half with the lower own-error
estimate, averaged over the last SMOOTH calls. p_deg is the running maximum of that score and 0 until the first
call: the only warm-up is the CONTEXT lines the network needs, no assumption on when damage can start. Class probabilities are 1 - p_deg for clean and p_deg shared over
classes 1-4 in the network's proportions. State lives in the detector object only; the network weights are read
once per process and never change.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np

from copilot.learned.data import CONTEXT, WIDTH, prepare

CHECKPOINT = Path(__file__).with_name("models") / "t3_doubletip.pt"
EVERY = 16
SMOOTH = 3
_ESTIMATORS: dict = {}


def _estimator(checkpoint):
    path = str(checkpoint)
    if path not in _ESTIMATORS:
        from copilot.learned.infer import TipEstimator
        _ESTIMATORS[path] = TipEstimator(path)
    return _ESTIMATORS[path]


class LearnedTipDetector:
    checkpoint = CHECKPOINT
    every = EVERY

    def __init__(self, scan_info: dict, checkpoint=None, every: int | None = None) -> None:
        self.pitch = float(scan_info["pixel_size_nm"])
        self.every = int(every or self.every)
        self.est = _estimator(checkpoint or self.checkpoint)
        self.rows_t: deque = deque(maxlen=CONTEXT)
        self.rows_r: deque = deque(maxlen=CONTEXT)
        self.scores: deque = deque(maxlen=SMOOTH)
        self.p_deg = 0.0
        self.share = np.full(4, 0.25)

    def step(self, y: int, row_trace: np.ndarray, row_retrace: np.ndarray):
        self.rows_t.append(np.array(row_trace, np.float32))
        self.rows_r.append(np.array(row_retrace, np.float32))
        if len(self.rows_t) == CONTEXT and (y - CONTEXT + 1) % self.every == 0:
            t, r = np.stack(self.rows_t), np.stack(self.rows_r)
            n = t.shape[1]
            x = np.stack([prepare(t, r, CONTEXT - 1, 0), prepare(t, r, CONTEXT - 1, n - WIDTH)])
            raw = self.est.run(x, self.pitch)
            best = int(np.argmin(raw["log_err"]))
            probs = raw["cls"][best].astype(np.float64)
            self.scores.append(1.0 - probs[0])
            score = float(np.mean(self.scores))
            if score > self.p_deg:
                self.p_deg = score
                rest = probs[1:]
                self.share = rest / rest.sum() if rest.sum() > 0 else np.full(4, 0.25)
        return self.p_deg, np.concatenate([[1.0 - self.p_deg], self.p_deg * self.share])


class RandomWeightsDetector(LearnedTipDetector):
    """Untrained network with fixed weights: checks the harness plumbing on a PC without the trained model."""

    def __init__(self, scan_info: dict) -> None:
        if "random" not in _ESTIMATORS:
            import tempfile
            import torch
            from copilot.learned.infer import TipEstimator
            from copilot.learned.tipnet import TipNet
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                path = Path(tmp) / "random.pt"
                torch.save({"model": TipNet().state_dict(), "step": 0}, path)
                _ESTIMATORS["random"] = TipEstimator(path)
        super().__init__(scan_info, checkpoint="random")


def _self_check() -> None:
    import time
    from copilot.official.scoring import score, summary
    names = ["RandomWeightsDetector"] + (["LearnedTipDetector"] if CHECKPOINT.is_file() else [])
    for name in names:
        t0 = time.perf_counter()
        rep = score(f"copilot.learned.detector:{name}", "val", tau=0.5, limit=2, workers=2, audit_cuts=2)
        print(f"ok   {name}: 2 val scans through the official harness, replay audit passed with 2 cuts per scan "
              f"({time.perf_counter() - t0:.0f} s): {summary(rep)}")
    if len(names) == 1:
        print(f"note trained model not found, not checked: {CHECKPOINT}")
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        from copilot.official.scoring import score, summary
        rep = score("copilot.learned.detector:LearnedTipDetector", sys.argv[1], workers=4,
                    limit=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
        print(summary(rep))
    else:
        _self_check()
