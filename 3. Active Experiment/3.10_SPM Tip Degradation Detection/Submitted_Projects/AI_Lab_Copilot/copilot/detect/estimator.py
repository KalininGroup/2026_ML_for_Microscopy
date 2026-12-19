"""Adapter: the official tip-event detector as a `copilot.contracts.Estimator` (track A).

    from copilot.detect.estimator import TipEventEstimator
    est = TipEventEstimator()
    est.reset(header)                       # ScanHeader; fresh detector per scan
    rec = est.step(line_record)             # TrackerRecord: p_event, class_probs, stripe_state, segment, events
    out = est.finalize()                    # the detector's finalize, if it has one (None otherwise)

    F:/Anaconda/envs/microhack/python.exe -m copilot.detect.estimator   # self-check

Reads only `line`, `height_trace`, `height_retrace` and `pixel_size_nm` of each LineRecord, like an official
detector. One event at most: raised on the first line with p_deg >= `tip_event.TAU`, kind = most likely class
at that line. Several events per scan, tips per segment and redo belong to the A4 tracker.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.detect.tip_event import TAU, X_INFO, TipEventDetector


class TipEventEstimator:
    """`Estimator` around `TipEventDetector`; no state survives `reset`."""

    def __init__(self, tau: float | None = None, model: Path | str | None = None) -> None:
        self.tau, self.model = tau, model  # None: the default model, the model's own level
        self._det: TipEventDetector | None = None

    def reset(self, header: c.ScanHeader) -> None:
        self._det = TipEventDetector({"pixel_size_nm": header.pixel_size_nm, "n_columns": header.n_px}, self.model, self.tau)
        self._segment = 0

    def step(self, rec: c.LineRecord) -> c.TrackerRecord:
        p, probs = self._det.step(rec.line, rec.height_trace, rec.height_retrace)
        events = ()
        if self._segment == 0 and p >= self._det.tau:
            kind = c.CLASSES[1 + int(np.argmax(probs[1:]))]
            events = (c.TipEvent(line=rec.line, kind=kind, confidence=float(p), source="tip_event"),)
            self._segment = 1
        state = "informative" if self._det._x[X_INFO] > 0.0 else "flat"  # the detector's structure flag of this line
        return c.TrackerRecord(line=rec.line, p_event=p, class_probs=tuple(probs), stripe_state=state,
                               segment=self._segment, events=events)

    def finalize(self) -> dict | None:
        fin = getattr(self._det, "finalize", None)
        return fin() if fin else None


def _self_check() -> None:
    from copilot.official import datasets

    lab = datasets.label("tune", 2)  # abrupt fracture, beads, 1 nm/px (same scan as tip_event's self-check)
    scan = datasets.generate(lab)
    t, r = scan["height_trace"], scan["height_retrace"]
    px = float(lab["pixel_size_nm"])
    header = c.ScanHeader.official({"scan_id": lab["scan_id"], "pixel_size_nm": px, "n_lines": t.shape[0],
                                    "n_columns": t.shape[1]})
    est, det = TipEventEstimator(), TipEventDetector({"pixel_size_nm": px, "n_columns": t.shape[1]})
    assert isinstance(est, c.Estimator)
    est.reset(header)
    recs = [est.step(c.LineRecord.official(y, t[y], r[y], px)) for y in range(t.shape[0])]
    ref = [det.step(y, t[y], r[y]) for y in range(t.shape[0])]
    assert all(rec.p_event == p and np.allclose(rec.class_probs, q) for rec, (p, q) in zip(recs, ref))
    events = [e for rec in recs for e in rec.events]
    first = next(y for y, (p, _) in enumerate(ref) if p >= TAU)
    assert len(events) == 1 and events[0].line == first, (events, first)
    assert all(rec.segment == (rec.line >= first) for rec in recs)
    assert {rec.stripe_state for rec in recs} <= set(c.STRIPE_STATES)
    round_trip = c.loads(c.dumps(recs[first]))
    assert round_trip.events[0].kind == events[0].kind
    est.reset(header)  # fresh state: the same scan gives the same records
    again = [est.step(c.LineRecord.official(y, t[y], r[y], px)) for y in range(t.shape[0])]
    assert all(a.p_event == b.p_event and a.events == b.events for a, b in zip(recs, again))
    print(f"{lab['scan_id']} (class {lab['degradation_class']}, onset {lab['onset_line']}): event at line "
          f"{events[0].line}, kind {events[0].kind}, p {events[0].confidence:.3f}")
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
