"""Baseline skill: sharpen an image by coordinate search over the knobs.

Deliberately simple. It is the reference the Workshop has to beat, and it uses only
numpy so it can be dropped into a self-contained challenge submission.
"""

from __future__ import annotations

import numpy as np


def sharpness(img: np.ndarray) -> float:
    """Mean squared gradient, normalised by image variance scale. Higher is sharper."""
    img = np.asarray(img, dtype=float)
    gy, gx = np.gradient(img)
    return float(np.mean(gx**2 + gy**2))


def coordinate_search(
    instrument,
    spans: dict[str, float],
    rounds: int = 3,
    points: int = 5,
    metric=sharpness,
) -> dict:
    """For each knob in turn, try `points` values across its span and keep the best.

    The span halves each round. Stops early if the instrument refuses an acquisition
    (budget used up), leaving the knobs at the best values seen.
    Acquisitions used: at most len(spans) * points * rounds.
    """
    best = dict(instrument.state())
    spans = dict(spans)
    best_score = None
    used = 0
    try:
        for _ in range(rounds):
            for knob, span in spans.items():
                centre = best.get(knob, 0.0)
                trials = []
                for value in np.linspace(centre - span, centre + span, points):
                    instrument.set(**{knob: float(value)})
                    score = metric(instrument.acquire())
                    used += 1
                    trials.append((score, float(value)))
                score, value = max(trials)
                if best_score is None or score >= best_score:
                    best_score, best[knob] = score, value
                instrument.set(**{knob: best[knob]})
            spans = {k: v / 2 for k, v in spans.items()}
    except RuntimeError as stop:   # raised by the flight controller when the gate blocks
        instrument_note = str(stop)
    else:
        instrument_note = ""
    try:
        instrument.set(**{k: best[k] for k in spans})
    except RuntimeError:
        pass
    return {"knobs": {k: best[k] for k in spans}, "metric": best_score, "acquisitions": used, "note": instrument_note}
