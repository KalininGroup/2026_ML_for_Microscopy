"""The real parts of the scan process (`--brain real`), and a simulated scan on which they can work.

    tip and events    track A's `TipTracker` (official mode; a new one for every scan)
                      plus the second-tip check `copilot.doubletip`: when it finds a second apex it raises an event of
                      kind double_tip, and from then on the tip is the one it read (two apexes)
    quality           track Q's `quality_score` on the lines since the last tip event, with the tracker's tip
    speed             track B's `SpeedPlanner` at the scan's line rate (time moved from flat ground to edges),
                      constant speed from a tip event until the new tip is estimated

Nothing here reads the simulated truth. The runner hands these parts `blind_header` and `blind_record` only.
Two things are taken as known, as an operator knows them: the probe as delivered (header.nominal_tip) and the
sample class. The class enters as 12 reference surfaces from the same generator with other seeds.

Quality (rules of the track Q page and of `copilot.quality.segments`)
- Scored are the valid lines since the last tip event (or the scan start), from MIN_LINES = 64 lines on, every
  EVERY = 16 lines and whenever the tip estimate changes. In between the last score is repeated
  (`parts["scored_at"]`). Before that there is no number; `parts["state"]` says why.
- `general` = grade of the error within the lines, `tip` = tip grade, `parts["combined"]` = the worse of the two.
  `parts["tip_error_nm"]`, `["tracking_nm"]`, `["line_noise_nm"]` are the error budget, nm rms: estimated tip against the fresh one
  on the reference surfaces; feedback lag and noise (`copilot.mcp.budget`) of the recorded lines. Not shares of a whole: they do not add up.
  The alarm compares `combined` with the goal. `parts["limited_by"]` names the worse one.
- The tip grade is withheld (None, with the reason in `parts["tip_state"]`) without a tip estimate, when the tracker's
  confidence is below MIN_CONFIDENCE (its fallback radius), and after an event of kind double tip or debris, which
  the tracker's round tip cannot describe (a tip with a second apex from the second-tip check can be graded; its lines count from
  the first doubled line on, which is before the report). The kind of damage the tip alarm names is not used: the alarm in use calls
  most blunted tips double (track A, 2026-12-16), so its events are passed on with kind "unknown". After such an event the grade is
  also withheld if it exceeds LOOKS_FRESH: the tip has changed, yet the estimated round tip shows no damage, so it
  misses something (a second apex, as a rule, until the second-tip check finds it). After an event without a tip grade there is no `combined`:
  a number that leaves out the damaged tip would mislead. The alarm then looks at the error within the lines alone.

The scene (`real_scene`): spikes and pillars 8 to 14 nm high at 1 nm/px, one per 64 nm cell, so that every stretch of
the scan holds something sharper than the tip; at line 200 (the tracker is silent before line 103) the radius goes
from 2 to 15 nm (abrupt fracture). How it was chosen, and how often it works: README.md.

    conda run --no-capture-output -n microhack python -m copilot.mcp.real --seeds 0-11     (table over seeds)
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import tempfile
from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.quality.segments import MIN_CONFIDENCE, MIN_LINES
from copilot.quality.line_check import LineCheck
from copilot.viewer.scan_view import LINE_CHECK, SECOND_TIP

__all__ = ["SegmentQuality", "EventPlanner", "real_parts", "real_scene", "spike_surface", "double_tip"]

EVERY = 16                              # lines between scores
RADIUS_AFTER_NM = 15.0
_SCENE, _REFERENCE = 1, 2               # separate random streams: a reference is never the scanned surface
_CHANNELS = ("height_trace", "height_retrace", "error_trace", "error_retrace")
_NO_ROUND_TIP = ("double_tip", "debris_pickup")
N_REFERENCES = 12                       # with 2 the tip error in nm reads about 15 % low (track Q, 2026-12-16)
LOOKS_FRESH = 0.9                       # tip grade; the fresh tip has 1


# ----------------------------------------------------------------------------------------------------------
# sample class
# ----------------------------------------------------------------------------------------------------------
def spike_surface(shape, pixel_size_nm: float, *key: int, cell_nm: float = 64.0) -> np.ndarray:
    """Cones (60 %) and flat-topped pillars, one per cell of a jittered grid of `cell_nm`, on 0.15 nm rms roughness."""
    from scipy import ndimage

    (ny, nx), px = shape, float(pixel_size_nm)
    rng = np.random.default_rng(list(key))
    rough = ndimage.gaussian_filter(rng.standard_normal((ny, nx)), 2.0 / px, mode="wrap")
    surface = rough * (0.15 / rough.std())
    x, y = np.arange(nx) * px, (np.arange(ny) * px)[:, None]
    cells = [max(1, round(n * px / cell_nm)) for n in (ny, nx)]
    pitch = [n * px / k for n, k in zip((ny, nx), cells)]
    features = np.zeros((ny, nx))
    for iy in range(cells[0]):
        for ix in range(cells[1]):
            r = np.hypot(x - (ix + rng.uniform(0.3, 0.7)) * pitch[1], y - (iy + rng.uniform(0.3, 0.7)) * pitch[0])
            height = rng.uniform(8.0, 14.0)
            if rng.random() < 0.6:
                shape_ = height * np.maximum(1.0 - r / rng.uniform(2.5, 4.0), 0.0)
            else:
                shape_ = height * (r <= rng.uniform(6.0, 11.0))
            np.maximum(features, shape_, out=features)
    return surface + features


def double_tip(seed: int) -> c.TipParams:
    """The fresh tip with a second apex 5 to 30 nm away along the line, up to 20 nm across it and 0 to 3 nm lower; the
    same draw as `results/track_b/damage_kinds.py`. Seeds 400-423 are the final test of the double-tip work."""
    r = np.random.default_rng([seed, 9])
    return c.TipParams(lobes=(c.Lobe(r.choice([-1, 1]) * r.uniform(5, 30), r.uniform(-20, 20), r.uniform(0, 3), 2.0, kind="apex"),))


def real_scene(*, n_lines: int = 512, n_px: int = 512, pixel_size_nm: float = 1.0, line_rate_hz: float = 3.0,
               change_line: int = 200, seed: int = 0, radius_nm: float = RADIUS_AFTER_NM,
               tip_after: c.TipParams | None = None, cell_nm: float = 64.0):
    """make_world(i): scan 0 with the tip change, every later one with a fresh tip. The worlds carry no truth, but can scan early
    lines again (`evidence.RescanWorld`);
    tip_after: the tip from change_line on (default: blunt, radius_nm). cell_nm: one spike or pillar per cell.
    `make_world.truth(i)` gives (tip per line, true surface) for the viewer's truth file."""
    from copilot.mcp.evidence import RescanWorld
    from copilot.samples.scan import sample_world

    if not 0 < change_line < n_lines:
        raise ValueError("change_line must lie inside the scan")
    surface = spike_surface((n_lines, n_px), pixel_size_nm, seed, _SCENE, cell_nm=cell_nm)

    def tips(i: int) -> list:
        after = tip_after or c.TipParams(radius_nm=radius_nm)
        return [c.NOMINAL_TIP] * n_lines if i else [c.NOMINAL_TIP] * change_line + [after] * (n_lines - change_line)

    def make_world(i: int):
        world = sample_world(surface, tips(i), pixel_size_nm=pixel_size_nm, line_rate_hz=line_rate_hz,
                             scan_seed=1000 * i + seed, scan_id=f"real-{seed}-scan-{i}", meta={"sample": "spikes"})
        world.truth.clear()
        return RescanWorld(world, surface, tips(i))

    make_world.truth = lambda i: (tips(i), surface)
    return make_world


# ----------------------------------------------------------------------------------------------------------
# quality
# ----------------------------------------------------------------------------------------------------------
def _num(x):
    return None if x is None or not math.isfinite(x) else round(float(x), 4)


class SegmentQuality:
    name = (f"real: track Q quality_score on the lines since the last tip event (every {EVERY} lines, from "
            f"{MIN_LINES} on), tip part with the tracker's tip")

    def __init__(self, make_references=None):
        self.make_references = make_references or (
            lambda px: [spike_surface((256, 256), px, k, _REFERENCE) for k in range(1, N_REFERENCES + 1)])

    def reset(self, header: c.ScanHeader) -> None:
        self.px, self.fresh = header.pixel_size_nm, header.nominal_tip
        self.references = self.make_references(self.px)
        self._grades: dict = {}                           # tip -> tip part: the dilations are the slow part
        self._out: list[c.Message] = []
        self._said = None
        self.lines = LineCheck()                          # warns about single lines, no effect on any grade
        self.lines.reset(header)
        self._start(0, None)

    def _start(self, line: int, kind: str | None) -> None:
        self.first, self.kind = line, kind
        self.rows: list[tuple] = []
        self.score: dict | None = None
        self.scored_tip = None

    def pop_messages(self) -> list[c.Message]:
        out, self._out = self._out, []
        return out

    def _tip_state(self, tr: c.TrackerRecord) -> str:
        if tr.tip is None:
            return "withheld: no tip estimate yet"
        if tr.tip_confidence is None or tr.tip_confidence < MIN_CONFIDENCE:
            return f"withheld: tip confidence below {MIN_CONFIDENCE} (tracker's fallback radius)"
        if self.kind in _NO_ROUND_TIP and not tr.tip.lobes:
            return f"withheld: event of kind {self.kind}, which the tracker's round tip cannot describe"
        return "assessed"

    def _compute(self, line: int, tr: c.TrackerRecord) -> dict:
        from copilot.mcp.budget import line_noise_nm
        from copilot.quality.score import quality_score, tip_part

        images = [np.stack(rows) for rows in zip(*(row for _, row in self.rows))]
        q = quality_score(*images, pixel_size_nm=self.px)
        tip_state = self._tip_state(tr)
        grade = tip_error = None
        if tip_state == "assessed":
            if tr.tip not in self._grades:
                self._grades[tr.tip] = tip_part(tr.tip, self.references, self.px, self.fresh)
            grade, tip_error = (self._grades[tr.tip][k] for k in ("tip", "tip_error_nm"))
            if self.kind == "unknown" and not tr.tip.lobes and grade > LOOKS_FRESH:
                tip_state, grade = "withheld: the tip has changed, but the estimated round tip shows no damage", None
                tip_error = None
        # the worst grade, as in quality_score, which would dilate the references again at every call
        parts = {"within": _num(q["within"])} | ({} if grade is None else {"tip": _num(grade)})
        ok = q["limited_by"] != "invalid"
        worst = min(parts, key=parts.get) if ok else "invalid"
        return {"state": "scored" if ok else "no number: raw-data check failed" if q["raw_ok"] is False
                else "no number: the error within the lines cannot be estimated",
                "combined": parts[worst] if ok and not (self.kind and grade is None) else None, "limited_by": worst, "within": parts["within"],
                "tip": _num(grade), "tip_state": tip_state, "first_line": self.first, "n_lines": len(self.rows),
                "scored_at": line, "tip_error_nm": _num(tip_error),
                "line_noise_nm": _num(line_noise_nm(*images[:2])) if ok else None, **{k: _num(q[k]) for k in ("within_error_nm", "noise_nm", "tracking_nm", "lag_px",
                                                              "raw_ratio", "noise_grade", "lag_grade")}}

    def __call__(self, rec: c.LineRecord, tr: c.TrackerRecord, min_quality: float,
                 nominal: c.TipParams) -> c.QualityRecord:
        odd = self.lines.step(rec)
        if odd is not None:
            self._out.append(c.Message(f"line {odd} does not fit its neighbours in either pass", level="warning", line=odd, source=LINE_CHECK))
        if tr.events:
            ev = tr.events[-1]
            if ev.source == SECOND_TIP:                   # dated back: the lines since then stay
                rows, first = self.rows, max(self.first, ev.onset_line)
                self._start(first, ev.kind)
                self.rows = [r for r in rows if r[0] >= first]
            else:
                self._start(rec.line, ev.kind)
        valid = tr.stripe_state != "invalid" and rec.error_trace is not None and rec.error_retrace is not None
        if valid:
            self.rows.append((rec.line, tuple(getattr(rec, name) for name in _CHANNELS)))
        n = len(self.rows)
        if valid and n >= MIN_LINES and ((n - MIN_LINES) % EVERY == 0 or tr.tip != self.scored_tip):
            self.score, self.scored_tip = self._compute(rec.line, tr), tr.tip
        s = self.score or {"state": f"no number yet: {MIN_LINES} valid lines are needed since "
                                    + ("the scan start" if self.kind is None else f"the tip event at line {self.first}"),
                           "combined": None, "limited_by": None, "within": None, "tip": None,
                           "tip_state": "not assessed yet", "first_line": self.first, "n_lines": n}
        self._tell(rec.line, s)
        return c.QualityRecord(line=rec.line, general=s["within"], tip=s["tip"], goal=min_quality,
                               alarm=any(x is not None and x < min_quality for x in (s["combined"], s["within"])),
                               parts={k: v for k, v in s.items() if k not in ("within", "tip")})

    def _tell(self, line: int, s: dict) -> None:
        """A message whenever the kind of answer changes."""
        now = (s["state"], s["tip_state"])
        if now == self._said:
            return
        self._said = now
        if s["state"] != "scored":
            text, level = f"quality: {s['state']}", "info" if self.score is None else "warning"
        elif s["tip"] is None:
            text, level = (f"quality {s['within']:.2f} from the error within the lines alone; tip grade "
                           f"{s['tip_state']}", "warning" if self.kind else "info")
        else:
            text, level = (f"quality {s['combined']:.2f}, limited by {s['limited_by']} (within the lines "
                           f"{s['within']:.2f}, tip {s['tip']:.2f}), lines {s['first_line']} to {line}", "info")
        self._out.append(c.Message(text, level=level, line=line, source="quality"))


# ----------------------------------------------------------------------------------------------------------
# speed
# ----------------------------------------------------------------------------------------------------------
class EventPlanner:
    """`SpeedPlanner` with constant speed from a tip event until the tracker has the new tip: repeating the last
    profile instead runs fast over every edge that has moved since, which smears them. Fixed time
    per line: with the line rate left to the planner (target error) the tracker marks many lines after a tip event
    as invalid, see README.md."""
    name = ("real: track B SpeedPlanner, fixed time per line, constant speed from a tip event until the new tip is estimated")

    def reset(self, header: c.ScanHeader) -> None:
        from copilot.control.speed import SpeedPlanner

        self.planner = SpeedPlanner(line_rate_hz=header.line_rate_hz)
        self.planner.reset(header)
        self.frozen, self._out = False, []

    def plan(self, line: int, last: c.LineRecord | None) -> c.Action:
        return self.planner.plan(line, last)

    def observe(self, tr: c.TrackerRecord) -> None:
        if tr.events and not self.frozen:
            self.frozen = True
            self.planner.dwell = np.full_like(self.planner.dwell, self.planner.dwell.mean())
            self.planner.freeze()
            self._out.append(c.Message("constant speed until the new tip is estimated", line=tr.line, source="speed"))
        elif self.frozen and not tr.events and tr.tip is not None:
            self.frozen = False
            self.planner.resume()
            self._out.append(c.Message("speed planning resumed", line=tr.line, source="speed"))

    def pop_messages(self) -> list[c.Message]:
        out, self._out = self._out, []
        return out


# ----------------------------------------------------------------------------------------------------------
def real_parts(tip_model: str | None = None):
    """(make_estimator, quality, planner) for `run_session(..., blind=True)`. tip_model: model file of track A's alarm, for
    example "model_v1.npz" (None: the one in use)."""
    import copilot.official.scoring  # noqa: F401  (sets the BLAS DLL folder on Windows)
    from copilot.doubletip.doubletip import DoubleTip
    from copilot.tracker.tracker import TipTracker

    class Tracker(TipTracker):
        name = "real: track A TipTracker on the recorded heights, with the classical check for a second tip"

        def reset(self, header):
            super().reset(header)
            self.second = DoubleTip()
            self.second.reset(header)

        def step(self, rec):
            tr, told = super().step(rec), self.second.finding is not None
            self.second.step(rec)
            f = self.second.finding
            # the alarm says that the tip changed, not how: see the module text
            tr = dataclasses.replace(tr, events=tuple(dataclasses.replace(e, kind="unknown") for e in tr.events))
            if f is None:
                return tr
            new = () if told else (c.TipEvent(rec.line, f.first_line, "double_tip", f.share, tr.tip, f.tip, SECOND_TIP),)
            return dataclasses.replace(tr, tip=f.tip, tip_confidence=f.share, segment=tr.segment + 1, events=tr.events + new)

    return lambda header: Tracker(model=tip_model), SegmentQuality(), EventPlanner()


# ----------------------------------------------------------------------------------------------------------
# behaviour over seeds (here, and only here, the true change line is used: for the delay)
# ----------------------------------------------------------------------------------------------------------
def _seed_row(job) -> dict:
    seed, change, min_quality, model = job
    from copilot.mcp.runner import run_session
    from copilot.viewer.scan_view import ScanView

    out = {"seed": seed}
    with tempfile.TemporaryDirectory(prefix="copilot_seed_", ignore_cleanup_errors=True) as tmp:
        scene = real_scene(seed=seed, change_line=change)
        for tag, make_world in (("changed", scene), ("fresh", lambda i: scene(1))):
            run_session(Path(tmp) / tag, make_world, *real_parts(model), blind=True, hold_s=0.0, speedup=None,
                        goal={"text": "seed table", "min_quality": min_quality})
            v = ScanView.from_log(Path(tmp) / tag / "scan_000.jsonl")
            alarms = [q for i, q in enumerate(v.quality) if q.alarm and not (i and v.quality[i - 1].alarm)]
            out[tag] = {"events": [(e.line, e.kind) for e in v.events],
                        "alarms": [(q.line, q.parts["limited_by"], q.parts["combined"]) for q in alarms],
                        "radius": None if v.tips[-1] is None else round(v.tips[-1].radius_nm, 1),
                        "no_number": sum("raw-data" in q.parts["state"] for q in v.quality),
                        "grades": [(q.line, q.tip) for q in v.quality if v.events and q.line > v.events[0].line
                                   and q.tip is not None][:1],
                        "withheld": any("event of kind" in q.parts["tip_state"] for q in v.quality),
                        "seconds": round(float(np.nansum(v.line_duration_s)))}
    return out


def _seeds(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv=None) -> int:
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(prog="python -m copilot.mcp.real", description="The real parts over several seeds of "
                                 "the demo scene: one scan with the tip change, one with a fresh tip, no agent.")
    ap.add_argument("--seeds", default="0-11", help="first-last (default 0-11)")
    ap.add_argument("--change-line", type=int, default=200)
    ap.add_argument("--min-quality", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tip-model", help="model file of the tip alarm, e.g. model_v1.npz (default: the one in use)")
    args = ap.parse_args(argv)
    rows = []
    print("seed | first event after the change: line, delay, kind | false events | alarm: line, limited by, grade | tip "
          "at the end nm | fresh tip: events, alarms | lines without number | scan s")
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(_seed_row, [(s, args.change_line, args.min_quality, args.tip_model) for s in _seeds(args.seeds)]):
            rows.append(r)
            a, f = r["changed"], r["fresh"]
            hit = next((e for e in a["events"] if e[0] >= args.change_line), None)
            false = [e[0] for e in a["events"] if e != hit]
            found = "missed" if hit is None else f"{hit[0]}, {hit[0] - args.change_line}, {hit[1]}"
            alarm = ("; ".join(f"{x}, {by}, {g:.2f}" for x, by, g in a["alarms"])
                     or ("none, tip grade withheld" if a["withheld"] else "none"))
            print(f"{r['seed']} | {found} | {false or 0} | {alarm} | {a['radius']} | {len(f['events'])}, "
                  f"{len(f['alarms'])} | {a['no_number']} + {f['no_number']} | {a['seconds']} + {f['seconds']}", flush=True)
    firsts = [next((e for e in r["changed"]["events"] if e[0] >= args.change_line), None) for r in rows]
    found = [e for e in firsts if e is not None]
    kinds = {k: sum(e[1] == k for e in found) for k in c.CLASSES[1:]}
    print(f"event found in {len(found)} of {len(rows)} scans, median delay "
          f"{np.median([e[0] - args.change_line for e in found]) if found else math.nan:g} lines; kind named (true: "
          f"abrupt_fracture) {kinds}; tip grade given in {sum(bool(r['changed']['grades']) for r in rows)}; alarm limited by "
          f"the tip in {sum(any(x[1] == 'tip' for x in r['changed']['alarms']) for r in rows)}; false events "
          f"{sum(len(r['changed']['events']) - (e is not None) for r, e in zip(rows, firsts))} in the scans with the "
          f"change, {sum(len(r['fresh']['events']) for r in rows)} in {len(rows)} scans with a fresh tip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
