"""Quality score per tip segment: track A's `TipTracker` finds the tip events and gives one tip per segment, and
`score.quality_score` scores the lines of each segment with that tip (package B3, connection to the tip estimate).

    out = score_segments(height_trace, height_retrace, header, references)
    out["segments"]      one dict per segment: first_line, n_lines, the tip and its confidence, the score
    out["worst"]         index of the segment with the lowest combined grade (None if none could be scored)

The fresh tip is `header.nominal_tip`, the probe as delivered. A segment shorter than MIN_LINES is listed without a
score. `tip_usable` is False when the tracker fell back to its fixed radius or reports less than MIN_CONFIDENCE: the
tip grade is then withheld (`tip` NaN, `tip_assessed` False) and `combined` rests on the within error alone.
The tracker's confidence is a heuristic and its radius is approximate; near the fresh radius the tip grade is not
usable with such an estimate (see the track Q page).

Self-check, from the repo root: `conda run -n microhack python -m copilot.quality.segments` (needs the Auburn
emulator, AUBURN_ROOT): one scan with two tip changes, estimated tips against the true ones.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from copilot import contracts as c
from copilot.quality.score import quality_score

__all__ = ["MIN_LINES", "MIN_CONFIDENCE", "score_segments"]

MIN_LINES = 64
MIN_CONFIDENCE = 0.11                      # the tracker's fallback radius carries at most 0.1


def score_segments(height_trace, height_retrace, header: c.ScanHeader, references, error_trace=None,
                   error_retrace=None, *, tips=None, starts=None, tracker=None, error_scale: float = 1.0) -> dict:
    """Score every tip segment of a scan. tips and starts (first line of each segment) given: used as they are,
    for example the truth in simulation. Otherwise `tracker` (default: a new `TipTracker`) is run on the heights."""
    T, R = np.asarray(height_trace), np.asarray(height_retrace)
    if (tips is None) != (starts is None):
        raise ValueError("give both tips and starts, or neither")
    if tips is None:
        if tracker is None:
            from copilot.tracker.tracker import TipTracker
            tracker = TipTracker()
        tracker.reset(header)
        recs = [tracker.step(c.LineRecord.official(y, T[y], R[y], header.pixel_size_nm)) for y in range(T.shape[0])]
        tracker.finalize()
        tips = list(tracker.segment_tips)
        segment = np.array([rec.segment for rec in recs])
        starts = [int(np.flatnonzero(segment == k)[0]) for k in range(len(tips))]
        last = [recs[int(np.flatnonzero(segment == k)[-1])].tip_confidence for k in range(len(tips))]
        confidence = [math.nan if v is None else float(v) for v in last]
    else:
        tips, starts, confidence = list(tips), [int(s) for s in starts], [1.0] * len(tips)
    stops = starts[1:] + [T.shape[0]]
    references = list(references)
    segments = []
    for tip, a, b, conf in zip(tips, starts, stops, confidence):
        seg = {"first_line": a, "n_lines": b - a, "tip_estimate": tip, "tip_confidence": conf,
               "tip_usable": tip is not None and conf >= MIN_CONFIDENCE}
        if b - a >= MIN_LINES:
            errs = (None, None) if error_trace is None or error_retrace is None else (error_trace[a:b], error_retrace[a:b])
            seg.update(quality_score(T[a:b], R[a:b], *errs, pixel_size_nm=header.pixel_size_nm,
                                     tip=tip if seg["tip_usable"] else None, references=references,
                                     fresh_tip=header.nominal_tip, error_scale=error_scale))
        segments.append(seg)
    scored = [k for k, s in enumerate(segments) if not math.isnan(s.get("combined", math.nan))]
    return {"segments": segments, "worst": min(scored, key=lambda k: segments[k]["combined"]) if scored else None}


def _self_check() -> int:
    from copilot.official import datasets
    from copilot.tracker.tracker import CHANGES, two_event_scan

    scan = two_event_scan(2)
    header = scan["header"]
    surfaces = datasets._sim(True)[0]
    refs = [np.asarray(surfaces.generate_surface(scan["kind"], seed=s, pixel_size_nm=header.pixel_size_nm), dtype=float)
            for s in (9001, 9002)]
    true_tips = [c.TipParams(radius_nm=r) for r in scan["true_radii"]]
    true = score_segments(scan["trace"], scan["retrace"], header, refs, tips=true_tips, starts=[0, *CHANGES])
    est = score_segments(scan["trace"], scan["retrace"], header, refs)
    for name, out in (("true tips", true), ("tracker", est)):
        for k, s in enumerate(out["segments"]):
            print(f"{name:9s} segment {k}: line {s['first_line']:4d}, {s['n_lines']:3d} lines, radius "
                  f"{s['tip_estimate'].radius_nm if s['tip_estimate'] else math.nan:5.1f} nm (confidence "
                  f"{s['tip_confidence']:.2f}), within {s.get('within', math.nan):.3f}, tip {s.get('tip', math.nan):.3f}, "
                  f"combined {s.get('combined', math.nan):.3f} ({s.get('limited_by', 'too short')})", flush=True)
    t, e = ([s["tip"] for s in out["segments"]] for out in (true, est))
    checks = {
        "three segments": len(true["segments"]) == len(est["segments"]) == 3,
        "true tips: fresh segment 1, then falling": t[0] == 1.0 and 1 > t[1] > t[2],
        "tracker: fresh segment 1, then falling": e[0] == 1.0 and 1 > e[1] > e[2],
        "same worst segment": true["worst"] == est["worst"] == 2,
        "no error channel: raw check not available": all(s["raw_ok"] is None for s in est["segments"]),
    }
    weak = score_segments(scan["trace"][:300], scan["retrace"][:300], header, refs, tips=[None], starts=[0])
    checks["no tip: grade withheld, score kept"] = (not weak["segments"][0]["tip_assessed"]
                                                    and weak["segments"][0]["limited_by"] == "within")
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not all(checks.values()):
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
