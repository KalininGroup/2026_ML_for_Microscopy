"""Display-free state of one scan, rebuilt from log records. Every viewer front end draws from this.

    view = ScanView.from_log(path)                 # finished scan
    view = ScanView(); view.update(follower.poll())    # running scan, call repeatedly

Images are float32 (n_lines, n_px) with NaN in lines not scanned yet; per-line series are NaN until known.
"""
from __future__ import annotations

import numpy as np

from copilot.contracts import (CLASSES, Action, Command, LineRecord, Message, QualityRecord, ScanEnd, ScanHeader,
                               TipEvent, TipMap, TipParams, TrackerRecord)
from copilot.log import LogFollower

__all__ = ["ScanView", "LINE_CHECK", "SECOND_TIP", "second_tip_event"]

LINE_CHECK = "line check"                # source of the messages about single lines (`copilot.quality.line_check`)
SECOND_TIP = "second-tip check"          # source of the event raised by `copilot.doubletip` in the scan process

_CHANNELS = ("height_trace", "height_retrace", "error_trace", "error_retrace")


def second_tip_event(view, line: int | None = None) -> TipEvent | None:
    """The event of the second-tip check (up to `line`). From its line on the tracker records hold the tip with its second
    apex, and that tip holds for the lines from `onset_line` on."""
    return next((e for e in view.events if e.source == SECOND_TIP and (line is None or e.line <= line)), None)


class ScanView:
    """Attributes (after the header arrived): `header`; images `height_trace`, `height_retrace`,
    `error_trace`, `error_retrace`; per-line `t_start_s`, `line_duration_s`, `p_event`, `class_probs`
    (n_lines, 5), `stripe_state` (list), `tips` (list of TipParams or None), `tip_confidence`, `quality_general`,
    `quality_tip`; lists `events`, `quality`, `actions`, `commands`, `messages`, `tip_maps`; `lines_done`; `end`."""

    def __init__(self):
        self.header: ScanHeader | None = None
        self.end: ScanEnd | None = None
        self.lines_done = 0
        self.events: list[TipEvent] = []
        self.quality: list[QualityRecord] = []
        self.actions: list[Action] = []
        self.commands: list[Command] = []
        self.messages: list[Message] = []
        self.tip_maps: list[TipMap] = []
        self.unknown: list = []

    @classmethod
    def from_log(cls, path) -> "ScanView":
        view = cls()
        view.update(LogFollower(path).poll())
        return view

    def _start(self, header: ScanHeader) -> None:
        self.header = header
        ny, nx = header.n_lines, header.n_px
        for name in _CHANNELS:
            setattr(self, name, np.full((ny, nx), np.nan, dtype=np.float32))
        for name in ("t_start_s", "line_duration_s", "p_event", "tip_confidence", "quality_general", "quality_tip"):
            setattr(self, name, np.full(ny, np.nan))
        self.class_probs = np.full((ny, len(CLASSES)), np.nan)
        self.stripe_state: list = [None] * ny
        self.tips: list = [None] * ny

    def update(self, records) -> int:
        """Apply records in order; returns how many were applied."""
        n = 0
        for r in records:
            n += 1
            if isinstance(r, ScanHeader):
                self._start(r)
            elif self.header is None:
                raise ValueError("log does not start with a header")
            elif isinstance(r, LineRecord):
                for name in _CHANNELS:
                    row = getattr(r, name)
                    if row is not None:
                        getattr(self, name)[r.line] = row
                self.t_start_s[r.line] = np.nan if r.t_start_s is None else r.t_start_s
                self.line_duration_s[r.line] = np.nan if r.line_duration_s is None else r.line_duration_s
                self.lines_done = max(self.lines_done, r.line + 1)
            elif isinstance(r, TrackerRecord):
                self.p_event[r.line] = r.p_event
                self.class_probs[r.line] = r.class_probs
                self.stripe_state[r.line] = r.stripe_state
                self.tips[r.line] = r.tip
                self.tip_confidence[r.line] = np.nan if r.tip_confidence is None else r.tip_confidence
                self.events.extend(r.events)
            elif isinstance(r, TipEvent):
                if r not in self.events:
                    self.events.append(r)
            elif isinstance(r, QualityRecord):
                self.quality.append(r)
                self.quality_general[r.line] = np.nan if r.general is None else r.general
                self.quality_tip[r.line] = np.nan if r.tip is None else r.tip
            elif isinstance(r, TipMap):
                self.tip_maps.append(r)
            elif isinstance(r, Action):
                self.actions.append(r)
            elif isinstance(r, Command):
                self.commands.append(r)
            elif isinstance(r, Message):
                self.messages.append(r)
            elif isinstance(r, ScanEnd):
                self.end = r
            else:
                self.unknown.append(r)
        return n

    @property
    def tip(self) -> TipParams | None:
        """Latest tip estimate since the last tip event (the event's own line included), None if there is none yet."""
        first = max((ev.line for ev in self.events), default=0)
        for t in reversed(self.tips[first:self.lines_done] if self.header else []):
            if t is not None:
                return t
        return None
