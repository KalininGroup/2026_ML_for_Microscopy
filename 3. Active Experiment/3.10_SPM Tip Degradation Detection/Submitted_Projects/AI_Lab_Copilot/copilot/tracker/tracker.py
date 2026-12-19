"""Tip tracker (work package A4): any number of tip events, a causal tip per segment, redo, stripe states.

    from copilot.tracker.tracker import TipTracker
    trk = TipTracker()                       # official mode; TipTracker(free_mode=True) keeps the tip across images
    trk.reset(header)                        # ScanHeader
    rec = trk.step(line_record)              # TrackerRecord
    msgs = trk.pop_messages()                # Message records raised since the last call (invalid lines, redo)
    out = trk.finalize()                     # redo of the open segment; returns the official detector's finalize
    trk.events, trk.segment_tips             # events with redone tip_before / tip_after; one tip per segment

    F:/Anaconda/envs/microhack/python.exe -m copilot.tracker.tracker   # self-check (two-event scan)

Reads only `line`, `height_trace`, `height_retrace` of each LineRecord (pixel size from the header).

Events. Segment 0 is watched by the official `TipEventDetector`. When the segment's detector reaches p >= tau,
an event is raised at that line, the segment is closed, and a fresh `_SegmentDetector` (the same trees, but the score
is read relative to the segment's own early lines, see "Re-armed segments") is fed from the event line
on with its line index restarted at 0. So each segment is a new "scan" for the detector: its references are
built from the post-event tip, and its FIRST_LINE wait (103 lines) applies per segment. Accepted because the
model only knows scans whose first 103 lines are clean (it never saw an onset earlier, and its references need
those lines), so a detector fed mid-scan without the wait would compare against references it was not trained
with. Cost: a second event within 103 lines of the first alarm is raised no earlier than alarm + 103.
`p_event` and `class_probs` stay the official detector's answer over the whole scan (equal bit for bit to
`TipEventDetector` while no line is invalid), so the 3.10 answer does not change; events come from the segment
detectors. Event kind = most likely class of the segment detector at the alarm line; onset_line is None.

Tip per segment (causal). Every REFRESH lines of a segment, the new valid lines (plus HALF context lines before
them) are levelled and fed to Villarrubia blind estimation (`copilot.tip.villarrubia`, partial mode), starting
from the segment's previous raw estimate (`init_tip`, one fixed height step per segment), so the cost per scan is
one pass over the image. Kernel half-width, threshold and radius rule are `copilot.detect.segment_tip`'s: the
blind estimate is an outer bound limited by the scene's own sharpest features, so a radius is read relative to
segment 0 of the same image: R_k = R_start + (fit_k - fit_0), clipped to [nominal, 40 nm]; FALLBACK_NM (18 nm,
confidence 0.1) when an estimate pins nothing. Segment 0 reports the start tip (nominal, or the remembered tip in
free mode) with the confidence of its reference fit. A segment k >= 1 reports tip None until its first refresh.
tip_confidence = min(1, valid lines / 256) * pinned / (pinned + 20) (a heuristic, not calibrated).

Redo. On an event, the event carries tip_before = the last periodic estimate of the closed segment (causal).
Then the closed segment is re-estimated on all its valid lines from a flat start; the result replaces tip_before
in `self.events` (dataclasses.replace; the contracts are frozen, so the TrackerRecord keeps what was known at that
line) and goes out as a Message (level "info", source "tracker:redo"). The redo of segment 0 also replaces the
reference fit. tip_after of event k is filled in `self.events` when segment k+1 is redone (at the next event or
in `finalize`).

Stripe states (one line = one stripe here). invalid: any non-finite value; a constant line (peak-to-valley
< 1e-9 nm); clipping (a run of >= max(8, n_px / 128) pixels equal to the line's max or min, trace or
retrace); trace-retrace mismatch (median absolute deviation of trace - retrace) > MISMATCH x the median of the
last 256 valid lines (needs 16 valid lines first). Measured on 100 generated scans (`tune` 0-59, `tune_sparse`
0-39): mismatch ratio at most 1.19, tie runs at most 2 px, smallest peak-to-valley 0.86 nm, so no clean line
there is flagged. Invalid lines raise a Message (level "warning"), never update the tip (no refresh on them,
their rows are cut out of the Villarrubia input), and reach the detectors as a copy of the last valid line.
flat: the segment detector's structure flag is off (relief not above 6 sigma and 30 % of the largest so far).
informative: otherwise.

Re-armed segments (2026-12-15, `results/track_a/b1_rearm.py`). The official trees were fitted on scans that start
with a sharp 2 nm tip, and their absolute sharpness features read a constant blunt tip as damage: on 72 scenes with a
constant tip from line 0 a fresh detector alarms on 8 at 2 nm, 28 at 8 nm, 44 at 20 nm, 48 at 30 nm; with the absolute
features taken from the sharp run of the same scene, 12 to 20. So a re-armed segment alarms when its smoothed tree
score (logit) exceeds the median over its own lines BASELINE by REARM_LEVEL. `p` of a segment detector is that excess
on a scale where REARM_LEVEL maps to TAU; it is the event's confidence, not a calibrated probability.
Measured on 300 final-half scans (levels chosen on the other 300; abrupt radius steps, 6 analytic scene kinds, 1 and
5 nm/px), before -> now: false events after the first 100 -> 10 on the 240 scans with a change; second change found,
when the first was, 79 -> 59 of 86; scans with exactly the true events 66 -> 58 of 120 (two changes), 71 -> 104 of
120 (one change). Where both find the second change its mean latency rises from 48 to 76 lines (n 59).
Part of the 79 were chance hits of a detector that alarmed anyway. First events are the official detector's: in 34 of
120 two-change scans it does not see the first change before the second. A second tree model fitted on segments that
start at a changed tip was as good there (61 of 86, 10 false) but raised more false events after ramps, debris and on
sparse scenes; a higher alarm level alone lost most second events (32 of 86). Skipping 8 or 32 lines after an alarm
changed nothing. Confirming by a blunter Villarrubia window was rejected earlier (`results/track_a/a4_confirm.py`).

Memory across images (free mode only). `reset(header)` starts from the last tip of the previous image when the
tracker was built with free_mode=True and `header.meta.get("same_probe") is True`; otherwise from
header.nominal_tip. Official mode (default): no state survives reset.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.detect import segment_tip as st
from copilot.detect import tip_event
from copilot.detect.tip_event import FIRST_LINE, TAU, X_INFO, TipEventDetector, class_probs
from copilot.tip import villarrubia

REFRESH = 64            # lines between tip refreshes within a segment (32 left the chain blunt, 64 and 128 converge)
REF_ROWS = 256          # valid lines for full confidence
PIN_HALF = 20           # pinned kernel pixels for confidence 0.5
FALLBACK_CONF = 0.1
MISMATCH = 5.0          # trace-retrace mismatch, x the median of recent valid lines
MISMATCH_WINDOW = 256
MISMATCH_WARMUP = 16
FLAT_PTP_NM = 1e-9
BASELINE = (20, FIRST_LINE)   # local lines whose median score is a re-armed segment's baseline (no event there anyway)
REARM_LEVEL = 8.633     # alarm level above the baseline (logit); <= 5 % of 108 constant re-armed segments alarm


class _SegmentDetector(TipEventDetector):
    """The official detector on a re-armed segment, its score read relative to the segment's own early lines.

    step returns (p, class_probs) with p = sigmoid(score - baseline - REARM_LEVEL + logit(TAU)) of the current line
    (no running maximum), 0 before FIRST_LINE: p >= TAU exactly when the score is REARM_LEVEL above the baseline.
    Keeps the trees of model_v1: REARM_LEVEL was measured on their score scale (`results/track_a/b1_rearm.py`).
    """

    def __init__(self, scan_info: dict, tau: float) -> None:
        super().__init__(scan_info, "model_v1.npz", tau)
        self._early: list[float] = []
        self._baseline = math.nan

    def step(self, y: int, row_trace: np.ndarray, row_retrace: np.ndarray) -> tuple[float, np.ndarray]:
        super().step(y, row_trace, row_retrace)
        score = self._total / min(y + 1, self._smooth)
        if y < FIRST_LINE:
            if y >= BASELINE[0]:
                self._early.append(score)
            if y == FIRST_LINE - 1:
                self._baseline = float(np.median(self._early))
            return 0.0, class_probs(0.0, self._raw_cls)
        excess = score - self._baseline - REARM_LEVEL + math.log(self.tau / (1.0 - self.tau))
        p = 1.0 / (1.0 + math.exp(-min(max(excess, -30.0), 30.0)))
        return p, class_probs(p, self._raw_cls)


class _Segment:
    """Rows and Villarrubia state of one segment."""

    def __init__(self, start: int) -> None:
        self.start = start
        self.trace: list[np.ndarray] = []
        self.retrace: list[np.ndarray] = []
        self.valid: list[bool] = []
        self.sigma: list[float] = []         # per valid line
        self.done = 0                        # local rows already given to Villarrubia
        self.tip: np.ndarray | None = None   # raw kernel (nm, <= 0)
        self.step: float | None = None
        self.relief = 0.0
        self.fit: tuple[float, int] | None = None

    def thresh(self) -> float:
        return max(st.THRESH_SIGMAS * float(np.median(self.sigma)), 1e-6) if self.sigma else 1e-6


def _runs(valid: np.ndarray, a: int, b: int) -> list[tuple[int, int]]:
    """Maximal runs [s, e) of valid rows within [a, b)."""
    out, s = [], None
    for i in range(a, b):
        if valid[i] and s is None:
            s = i
        elif not valid[i] and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, b))
    return out


def _villarrubia(seg: _Segment, a: int, b: int, h: int, px: float) -> None:
    """Refine seg.tip with the valid rows [a, b) (local), each run with up to h valid context rows before it."""
    valid = np.asarray(seg.valid)
    thresh = seg.thresh()
    for s, e in _runs(valid, a, b):
        cs = s
        while cs > 0 and s - cs < h and valid[cs - 1]:
            cs -= 1
        img = st.level_image(np.asarray(seg.trace[cs:e], np.float64), np.asarray(seg.retrace[cs:e], np.float64))
        if seg.step is None:
            seg.step = villarrubia.default_step(img)
        seg.tip, _ = villarrubia.estimate_tip(img, 2 * h + 1, thresh, init_tip=seg.tip, row_range=(s - cs, e - cs),
                                              height_step=seg.step)
        seg.relief = max(seg.relief, float(np.percentile(img, 99.5) - np.percentile(img, 0.5)))
    if seg.tip is not None:
        seg.fit = st.fit_radius(seg.tip, px, thresh, 0.6 * seg.relief)
    seg.done = b


def _invalid_reason(t: np.ndarray, r: np.ndarray, recent: list[float]) -> tuple[str | None, float]:
    """(reason or None, mismatch of this line)."""
    if not (np.isfinite(t).all() and np.isfinite(r).all()):
        return "non-finite values", math.nan
    if min(float(np.ptp(t)), float(np.ptp(r))) < FLAT_PTP_NM:
        return "constant line", math.nan
    need = max(8, t.size // 128)
    for row in (t, r):
        for v in (row.max(), row.min()):
            m = np.concatenate(([0], (row == v).astype(np.int8), [0]))
            d = np.diff(m)
            if (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max() >= need:
                return "clipped (saturated) values", math.nan
    diff = t.astype(np.float64) - r.astype(np.float64)
    mis = float(np.median(np.abs(diff - np.median(diff))))
    if len(recent) >= MISMATCH_WARMUP:
        ref = float(np.median(recent[-MISMATCH_WINDOW:]))
        if mis > MISMATCH * ref:
            return f"trace-retrace mismatch {mis / ref:.1f} x the scan's noise", mis
    return None, mis


class TipTracker:
    """`copilot.contracts.Estimator` with any number of events, a tip per segment, redo and stripe states."""

    def __init__(self, tau: float | None = None, refresh: int = REFRESH, free_mode: bool = False,
                 model: Path | str | None = None) -> None:
        # model, tau of the first event's detector; None: the default model, the model's own level
        self.model, self.refresh, self.free_mode = model, int(refresh), bool(free_mode)
        self.tau = float(tau if tau is not None else TAU if model is None else tip_event.load_model(model)["tau"])
        self._carry: c.TipParams | None = None

    # ------------------------------------------------------------------------------------------------ protocol
    def reset(self, header: c.ScanHeader) -> None:
        if not self.free_mode:
            self._carry = None
        keep = self.free_mode and header.meta.get("same_probe") is True and self._carry is not None
        self.start_tip = self._carry if keep else header.nominal_tip
        self._r_min = header.nominal_tip.radius_nm
        self._px = float(header.pixel_size_nm)
        self._h = max(2, int(round(st.HALF_NM / self._px)))
        self._info = {"pixel_size_nm": self._px, "n_columns": int(header.n_px)}
        self._official = TipEventDetector(self._info, self.model, self.tau)
        self._det = self._official
        self._seg = _Segment(0)
        self._segs = [self._seg]
        self._ref: tuple[float, int] | None = None      # fit of segment 0 (reference)
        self._tip: c.TipParams | None = self.start_tip
        self._conf: float | None = None
        self._last_good: tuple[np.ndarray, np.ndarray] | None = None
        self._mismatch: list[float] = []
        self._outbox: list[c.Message] = []
        self.events: list[c.TipEvent] = []
        self.segment_tips: list[c.TipParams | None] = [self.start_tip]
        self.messages: list[c.Message] = []

    def step(self, rec: c.LineRecord) -> c.TrackerRecord:
        y = int(rec.line)
        t, r = rec.height_trace, rec.height_retrace
        reason, mis = _invalid_reason(np.asarray(t), np.asarray(r), self._mismatch)
        if reason is None:
            self._mismatch.append(mis)
            self._last_good = (t, r)
            ft, fr = t, r
        else:
            self._say(f"line {y} invalid: {reason}; not used for the tip", "warning", y, "tracker")
            ft, fr = self._last_good if self._last_good is not None else (np.zeros_like(t, np.float32),) * 2
        p, probs = self._official.step(y, ft, fr)
        ps, probs_s = (p, probs) if self._det is self._official else self._det.step(y - self._seg.start, ft, fr)
        seg = self._seg
        seg.trace.append(np.array(t, np.float32))
        seg.retrace.append(np.array(r, np.float32))
        seg.valid.append(reason is None)
        if reason is None:
            seg.sigma.append(st.combine_channels(t, r)[1])
        n = len(seg.valid)
        if reason is None and n - seg.done >= self.refresh:
            _villarrubia(seg, seg.done, n, self._h, self._px)
            self._update_tip()
        events = ()
        if ps >= self.tau:
            events = (self._event(y, float(ps), probs_s),)
        if reason is not None:
            state = "invalid"
        else:
            state = "informative" if self._det._x[X_INFO] > 0.0 else "flat"
        return c.TrackerRecord(line=y, p_event=p, class_probs=tuple(probs), stripe_state=state, tip=self._tip,
                               tip_confidence=self._conf, segment=len(self._segs) - 1, events=events)

    def finalize(self) -> dict | None:
        """Redo the open segment (fills tip_after of the last event, Message), then the official detector's
        finalize (per-line radius and surface for 3.10 scoring, unchanged by the tracker)."""
        self._redo(len(self._segs) - 1, self._segs[-1].start + len(self._segs[-1].valid))
        return self._official.finalize()

    def pop_messages(self) -> list[c.Message]:
        out, self._outbox = self._outbox, []
        return out

    # ------------------------------------------------------------------------------------------------ internals
    def _say(self, text: str, level: str, line: int, source: str) -> None:
        m = c.Message(text, level=level, line=line, source=source)
        self._outbox.append(m)
        self.messages.append(m)

    def _tip_of(self, k: int, seg: _Segment) -> tuple[c.TipParams | None, float | None]:
        if seg.fit is None:
            return (self.start_tip, None) if k == 0 else (None, None)
        n_valid = int(np.sum(seg.valid))
        conf = min(1.0, n_valid / REF_ROWS) * seg.fit[1] / (seg.fit[1] + PIN_HALF)
        if k == 0:
            return self.start_tip, conf
        ref, fit = self._ref, seg.fit
        if ref is None or max(ref[0], fit[0]) >= st._RGRID[-1] or min(ref[1], fit[1]) < 4:
            radius, conf = st.FALLBACK_NM, min(conf, FALLBACK_CONF)
        else:
            radius = float(np.clip(self.start_tip.radius_nm + fit[0] - ref[0], self._r_min, st.MAX_RADIUS_NM))
        return c.TipParams(radius_nm=radius, half_angle_deg=self.start_tip.half_angle_deg), conf

    def _update_tip(self) -> None:
        k = len(self._segs) - 1
        if k == 0:
            self._ref = self._seg.fit
        self._tip, self._conf = self._tip_of(k, self._seg)
        if self._tip is not None:
            self.segment_tips[k] = self._tip
            self._carry = self._tip if self.free_mode else None

    def _redo(self, k: int, line: int) -> None:
        """Re-estimate segment k on all its valid lines from a flat start; update the events and segment_tips."""
        old = self._segs[k]
        seg = _Segment(old.start)
        seg.trace, seg.retrace, seg.valid, seg.sigma = old.trace, old.retrace, old.valid, old.sigma
        _villarrubia(seg, 0, len(seg.valid), self._h, self._px)
        if k == 0:
            self._ref = seg.fit
        tip, _ = self._tip_of(k, seg)
        self.segment_tips[k] = tip
        if tip is not None and self.free_mode:
            self._carry = tip
        if k >= 1:
            self.events[k - 1] = dataclasses.replace(self.events[k - 1], tip_after=tip)
        if k < len(self.events):
            before = self.events[k].tip_before
            self.events[k] = dataclasses.replace(self.events[k], tip_before=tip)
        else:
            before = None
        was = "none" if before is None else f"{before.radius_nm:.1f} nm"
        now = "none" if tip is None else f"{tip.radius_nm:.1f} nm"
        fit = "nothing pinned" if seg.fit is None else f"raw fit {seg.fit[0]:.1f} nm, {seg.fit[1]} px pinned"
        self._say(f"redo segment {k} (lines {seg.start}-{line - 1}, all valid lines): tip {was} -> {now} ({fit})",
                  "info", line, "tracker:redo")

    def _event(self, y: int, p: float, probs: np.ndarray) -> c.TipEvent:
        kind = c.CLASSES[1 + int(np.argmax(probs[1:]))]
        ev = c.TipEvent(line=y, onset_line=None, kind=kind, confidence=p, tip_before=self._tip, tip_after=None,
                        source="tracker")
        k = len(self._segs) - 1
        self.events.append(ev)
        # the event line belongs to the new segment: move its row there
        old = self._seg
        new = _Segment(y)
        for name in ("trace", "retrace", "valid"):
            getattr(new, name).append(getattr(old, name).pop())
        if new.valid[0]:
            new.sigma.append(old.sigma.pop())
        old.done = min(old.done, len(old.valid))
        self._redo(k, y)
        self._seg = new
        self._segs.append(new)
        self.segment_tips.append(None)
        self._det = _SegmentDetector(self._info, self.tau)
        self._det.step(0, *(self._last_good if self._last_good is not None else (new.trace[0], new.retrace[0])))
        self._tip, self._conf = None, None
        return ev


# ---------------------------------------------------------------------------------------------------- self-check
CHANGES = (300, 700)


def two_event_scan(entry: int = 2, radii: tuple[float, float] = (12.0, 30.0)) -> dict:
    """A 1024-line scan with the scene, noise and confounders of `tune` entry `entry` (Auburn emulator) and two
    abrupt tip changes: nominal (2 nm) -> radii[0] at line CHANGES[0] -> radii[1] at CHANGES[1]."""
    from copilot.official import datasets
    surfaces, tips, twin = datasets._sim(True)
    lab = datasets.label("tune", entry)
    px = float(lab["pixel_size_nm"])
    surface = surfaces.generate_surface(lab["sample_category"], seed=lab["surface_seed"], pixel_size_nm=px)
    n = datasets.N
    schedule = ([tips.TipState()] * CHANGES[0] + [tips.TipState(radius_nm=radii[0])] * (CHANGES[1] - CHANGES[0])
                + [tips.TipState(radius_nm=radii[1])] * (n - CHANGES[1]))
    scan = twin.simulate_scan(surface, schedule, px, seed=lab["seed"], line_rate_hz=lab["line_rate_hz"],
                              confounders=twin.Confounders(**lab["confounders"]))
    header = c.ScanHeader(scan_id=f"two_event_{lab['scan_id']}", n_lines=n, n_px=scan["height_trace"].shape[1],
                          pixel_size_nm=px, source="afm_sim", meta={"sample": lab["sample_category"]})
    return {"trace": scan["height_trace"], "retrace": scan["height_retrace"], "header": header,
            "true_radii": (2.0, *radii), "kind": lab["sample_category"]}


def _run(trk: TipTracker, header: c.ScanHeader, trace: np.ndarray, retrace: np.ndarray):
    trk.reset(header)
    px = header.pixel_size_nm
    recs = [trk.step(c.LineRecord.official(y, trace[y], retrace[y], px)) for y in range(trace.shape[0])]
    trk.finalize()
    return recs, trk.pop_messages()


def _self_check() -> None:
    import time

    max_latency = 150
    for entry in (2,):                                    # beads at 1 nm/px
        scan = two_event_scan(entry)
        header, T, R = scan["header"], scan["trace"], scan["retrace"]
        trk = TipTracker()
        assert isinstance(trk, c.Estimator)
        t0 = time.perf_counter()
        recs, msgs = _run(trk, header, T, R)
        dt = time.perf_counter() - t0
        # 1. two events after the true changes, three tips, blunter in order
        events = [e for rec in recs for e in rec.events]
        lat = [e.line - ch for e, ch in zip(events, CHANGES)]
        radii = [tip.radius_nm for tip in trk.segment_tips]
        print(f"{header.scan_id} ({scan['kind']}, {header.pixel_size_nm:g} nm/px): events at lines "
              f"{[e.line for e in events]} (true changes {list(CHANGES)}, latency {lat}), kinds "
              f"{[e.kind for e in events]}; tips per segment {[round(v, 1) for v in radii]} nm "
              f"(true {list(scan['true_radii'])}), causal tip_before {[e.tip_before.radius_nm for e in events]}; "
              f"{dt:.1f} s for {T.shape[0]} lines", flush=True)
        assert len(events) == 2 and all(0 <= v <= max_latency for v in lat), (events, lat)
        assert len(trk.segment_tips) == 3 and radii[0] < radii[1] < radii[2], radii
        assert [rec.segment for rec in recs[events[0].line - 1:events[0].line + 1]] == [0, 1]
        assert trk.events[0].tip_after == trk.events[1].tip_before == trk.segment_tips[1]
        assert trk.events[1].tip_after == trk.segment_tips[2]
        assert sum(m.source == "tracker:redo" for m in msgs) == 3
        # 2. p_event / class_probs are the official detector's answer, bit for bit
        det = TipEventDetector({"pixel_size_nm": header.pixel_size_nm, "n_columns": header.n_px})
        ref = [det.step(y, T[y], R[y]) for y in range(T.shape[0])]
        assert all(rec.p_event == p and rec.class_probs == tuple(q) for rec, (p, q) in zip(recs, ref))
        assert all(rec.stripe_state != "invalid" for rec in recs)
        assert not [m for m in msgs if m.level == "warning"]
        # 3. records round-trip through the log format
        assert all(c.loads(c.dumps(rec)) == rec for rec in recs)
        assert all(c.loads(c.dumps(m)) == m for m in msgs) and c.loads(c.dumps(trk.events[1])) == trk.events[1]
        # 4. injected invalid lines: flagged, warned, tip unchanged on them, events unchanged
        bad_t, bad_r = T.copy(), R.copy()
        bad_t[500, 100:300] = np.nan
        for row in (bad_t[563], bad_r[563]):
            row[:] = np.minimum(row, np.percentile(row, 70))
        recs2, msgs2 = _run(TipTracker(), header, bad_t, bad_r)
        invalid = [rec.line for rec in recs2 if rec.stripe_state == "invalid"]
        warned = [m.line for m in msgs2 if m.level == "warning"]
        assert invalid == [500, 563] and warned == [500, 563], (invalid, warned)
        assert all(recs2[y].tip == recs2[y - 1].tip for y in invalid)
        assert [e.line for rec in recs2 for e in rec.events] == [e.line for e in events]
        tips2 = [recs2[y].tip.radius_nm for y in (499, 562, 640)]
        tips1 = [recs[y].tip.radius_nm for y in (499, 562, 640)]
        print(f"invalid lines {invalid} flagged ({[m.text.split(': ')[1] for m in msgs2 if m.level == 'warning']}),"
              f" tip unchanged on them; tip at lines 499 / 562 / 640: {tips2} nm (clean run {tips1})")
        # 5. official mode: nothing survives reset (dirty scan first, then the clean one)
        trk2 = TipTracker()
        _run(trk2, header, bad_t, bad_r)
        again, _ = _run(trk2, header, T, R)
        assert again == recs and trk2.events == trk.events and trk2.segment_tips == trk.segment_tips
        same = dataclasses.replace(header, meta={**header.meta, "same_probe": True})
        trk2.reset(same)
        assert trk2.step(c.LineRecord.official(0, T[0], R[0], header.pixel_size_nm)).tip == c.NOMINAL_TIP
        # 6. free mode: the last tip carries over to the next image of the same probe, not to another probe
        free = TipTracker(free_mode=True)
        free_recs, _ = _run(free, header, T, R)
        assert [rec.p_event for rec in free_recs] == [rec.p_event for rec in recs]
        free.reset(same)
        first = free.step(c.LineRecord.official(0, T[0], R[0], header.pixel_size_nm))
        assert first.tip == free.segment_tips[0] == trk.segment_tips[2], first.tip
        free.reset(header)
        assert free.step(c.LineRecord.official(0, T[0], R[0], header.pixel_size_nm)).tip == c.NOMINAL_TIP
        print(f"official reset leaves no state; free mode with meta same_probe starts the next image at "
              f"{first.tip.radius_nm:.1f} nm, without it at the nominal 2 nm")
    print("all checks passed")


if __name__ == "__main__":
    import copilot.official.scoring  # noqa: F401  (sets the BLAS DLL folder before numpy work)
    _self_check()
