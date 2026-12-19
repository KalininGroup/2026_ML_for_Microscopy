"""A real Nanosurf microscope in place of the simulator.

Complete, untested on hardware: an adapter written to Nanosurf's documented scripting interface; it connects to the
Naio software; scanning through it could not be tested because scripting is a separate option that we do not have. The
self-check runs against the fake instrument below. Before the first scan on an instrument, settle U1 to U8.

    conda run --no-capture-output -n microhack python -m copilot.mcp.nanosurf_world        (self-check, repo root)

    spm = connect()                                          # needs `pip install nanosurf`, Windows, software running
    make_world = instrument_scene(spm, ask_person, n_lines=256, n_px=256, pixel_size_nm=4.0, line_rate_hz=1.0)
    run_session(folder, make_world, make_estimator, quality, planner=None, speedup=None, blind=True)

`NanosurfWorld` is a `contracts.World` (header, step), so `copilot.mcp.runner` drives it like the simulator. It talks to
the classic control software (Naio, Easyscan 2, C3000, CoreAFM, CX) with its "Scripting Interface" option switched on.
Nanosurf Studio has another interface and is not covered.

What a person does, never this file: mount the tip, choose the operating mode, approach, retract, exchange the tip.

Sources of the calls
[demo]    the scan example inside the package, nanosurf 1.14.1, app/demo_scanning_and_lib_usage/scan_module/imaging_task.py
[manual]  Script Programmers Manual, chapters 7.9.1.14, 7.10 and 7.20; the 2020 edition installed with the Naio software and
          the 2022 edition on nanosurf.com name the same calls
Every call is documented in one of the two. What the documents leave open is marked UNVERIFIED in the code:
 U1  which line `Currentline` names while a line is being measured; we wait until it has moved on, as [demo] does
 U2  whether a backward row is stored by position (assumed) or in the order of measurement: `retrace_reversed`
 U3  whether `StartFrameUp` after `Pause` goes on at the next line, and what the tip does during the pause
 U4  at which line a change of speed, gain or setpoint takes effect; `diag["settings_sent_at_line"]` has the line at sending
 U5  separator of `GetLine`: ";" in [demo], "," in [manual]; both are read
 U6  that larger topography values mean a higher surface
 U7  which line times this instrument can do; the value is read back, and the one in force is in `diag["line_rate_hz"]`
 U8  unit and zero of the deflection channel, and that its unfiltered rows are the feedback error plus a constant
Differences from the simulator: no speed profile within a line, no clock, and the simulator's gain numbers mean nothing
here: without `gain_factors` a change of gains is refused. Without `deflection_to_error_nm` there is no error channel, and
then the quality score (`copilot.mcp.real`) gives no number and no alarm; the tip alarm still works.

Package versions (looked at, 2026-12-16): 1.14.1 has `nanosurf.SPM`; 2.0.7 has the same class as `nanosurf.com_proxy.SPM`,
but its description names only Studio and MobileS. 2.0.7 installs and imports without the instrument software.

Tried on 2026-12-16 with the Naio software 3.10.0.36 on PC Tim, no instrument, its built-in simulated microscope: `connect()` with
nanosurf-core 2.0.7 attaches to the program and reports that the scripting option is not active there. Without that option the
program hands out no scan object, so U1 to U8 are all still open.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from copilot import contracts as c

__all__ = ["connect", "NanosurfWorld", "instrument_scene"]

# numbers from the enums of nanosurf.com_proxy.Spm and the tables in [manual]
FORWARD, BACKWARD, DEFLECTION, TOPOGRAPHY, RAW, PHYSICAL = 0, 1, 0, 1, 0, 1
BOTH_DIRECTIONS, STATIC_AFM, NEWTON = 3, 2, 2
GAIN_MAX = 32767.0                                        # [manual]; a C3000 takes more


def connect():
    """The COM application object of the control software that is already running."""
    try:                                                  # not in environment.yml: only where an instrument is
        from nanosurf.com_proxy import SPM                # 2.x
    except ImportError:
        from nanosurf import SPM                          # 1.x
    spm = SPM()                                           # attaches to a running program, starts none
    if not spm.is_connected():
        raise ConnectionError("no Nanosurf control software is running")
    if not spm.is_scripting_enabled():
        raise ConnectionError('the "Scripting Interface" option of the control software is not active')
    return spm.application


def _row(text: str, n_px: int) -> np.ndarray:
    """Numbers of one `GetLine` string. With ";" between them a "," is a decimal comma (Windows number format). U5"""
    parts = text.replace(",", ".").split(";") if ";" in text else text.split(",")
    row = np.array([float(p) for p in parts if p.strip()])
    if row.size != n_px or not np.isfinite(row).all():
        raise ValueError(f"expected {n_px} finite numbers in a scan line, got {row.size}")
    return row


class NanosurfWorld:
    """One frame, bottom to top. Nothing moves before the first `step`. `app`: from `connect()`.

    spring_n_per_m: spring constant of the cantilever; needed to turn a setpoint in nm into the force the software wants.
    gain_factors: (IGain per Ki, PGain per Kp), found by a person on this instrument.
    deflection_to_error_nm: turns a row of the deflection channel into deflection minus setpoint in nm, for example
        `lambda v: 50.0 * (v - 0.2)` at 50 nm/V and a setpoint of 0.2 V. From the person's calibration.
    """

    def __init__(self, app, *, n_lines: int, n_px: int, pixel_size_nm: float, line_rate_hz: float,
                 nominal_tip: c.TipParams = c.NOMINAL_TIP, spring_n_per_m: float | None = None,
                 gain_factors: tuple[float, float] | None = None,
                 deflection_to_error_nm: Callable[[np.ndarray], np.ndarray] | None = None, retrace_reversed: bool = False,
                 scan_id: str = "nanosurf", poll_s: float = 0.02, timeout_s: float = 10.0):
        if min(n_lines, n_px) < 2 or not (pixel_size_nm > 0 and line_rate_hz > 0):
            raise ValueError("need at least 2 x 2 points, a positive pixel size and a positive line rate")
        self.app, self.scan, self.control = app, app.Scan, app.ZController                          # [manual]
        self.spring, self.gain_factors, self.reversed = spring_n_per_m, gain_factors, retrace_reversed
        self.to_error, self.rate = deflection_to_error_nm, float(line_rate_hz)
        self.poll_s, self.timeout_s = poll_s, timeout_s
        self._line, self._started, self._paused, self._closed = 0, False, False, False
        self._sent_at: int | None = None
        self._messages: list[c.Message] = []
        self.header = c.ScanHeader(scan_id=scan_id, n_lines=int(n_lines), n_px=int(n_px), source="nanosurf",
                                   pixel_size_nm=float(pixel_size_nm), line_rate_hz=float(line_rate_hz),
                                   nominal_tip=nominal_tip, meta={"tested_on_instrument": False})

    # --- what the runner calls ---------------------------------------------------------------------------------
    def step(self, action: c.Action | None = None) -> c.LineRecord | None:
        k = self._line
        if k >= self.header.n_lines or self._closed:
            return None
        if action is not None and action.line != k:
            raise ValueError(f"action is for line {action.line}, the next line is {k}")
        if not self._started:
            self._prepare()
        self._apply(action)
        if not self._started or self._paused:
            self.scan.StartFrameUp()                      # [demo]; [manual] also resumes a paused frame with it. U3
            self._started, self._paused = True, False
        if not self._wait(k):
            return None                                   # someone stopped the scan at the instrument
        trace, retrace = (1e9 * self._read(group, TOPOGRAPHY, k) for group in (FORWARD, BACKWARD))     # metres. U6
        errors = [None if self.to_error is None else self.to_error(self._read(group, DEFLECTION, k))
                  for group in (FORWARD, BACKWARD)]                                        # U8
        self._line = k + 1
        half = float(self.scan.Scantime)
        return c.LineRecord(line=k, pixel_size_nm=self.header.pixel_size_nm, height_trace=trace,
                            height_retrace=retrace, error_trace=errors[0], error_retrace=errors[1],
                            line_duration_s=2 * half,
                            diag={"line_rate_hz": 0.5 / half, "settings_sent_at_line": self._sent_at})

    def pause(self) -> None:
        """Hold the tip between two lines; the next `step` goes on."""
        if self._started and not self._closed and self.scan.IsScanning:
            self.scan.Pause()                             # [manual]. U3
            self._paused = True

    def close(self) -> None:
        """End the frame after the line in progress. The tip stays approached: retracting is up to a person."""
        if self._started and not self._closed:
            self.scan.Stop()                              # [demo]
        self._closed = True

    def pop_messages(self) -> list[c.Message]:
        out, self._messages = self._messages, []
        return out

    # --- inside ------------------------------------------------------------------------------------------------
    def _read(self, group: int, channel: int, k: int) -> np.ndarray:
        row = _row(self.scan.GetLine(group, channel, k, RAW, PHYSICAL), self.header.n_px)  # [demo]
        return row[::-1] if self.reversed and group == BACKWARD else row                   # U2

    def _prepare(self) -> None:
        h, s = self.header, self.scan
        if s.IsScanning:                                  # not ours: do not interrupt somebody's scan
            raise RuntimeError("the instrument is already scanning; stop that scan first")
        # the first and the last point lie on the edges of the image [manual]
        width, height = ((n - 1) * h.pixel_size_nm * 1e-9 for n in (h.n_px, h.n_lines))
        s.ImageSize(width, height)                        # [demo]
        s.Points, s.Lines = h.n_px, h.n_lines             # [demo]
        s.Measuremode = BOTH_DIRECTIONS                   # [manual]
        s.Scantime = 0.5 / self.rate                      # [demo]; time of one direction [manual]
        for name, want in (("Points", h.n_px), ("Lines", h.n_lines), ("ImageWidth", width), ("ImageHeight", height)):
            if not math.isclose(getattr(s, name), want, rel_tol=1e-3):
                raise RuntimeError(f"the instrument did not accept {name} = {want:g}, it has {getattr(s, name):g}")
        self._check_rate(self.rate)

    def _check_rate(self, want: float) -> None:
        got = 0.5 / float(self.scan.Scantime)             # U7
        if not math.isclose(got, want, rel_tol=0.01):
            self._say(f"asked for {want:g} Hz, the instrument runs at {got:.3g} Hz")

    def _say(self, text: str) -> None:
        self._messages.append(c.Message(text, level="warning", line=self._line, source="nanosurf"))

    def _apply(self, action: c.Action | None) -> None:
        if action is None:
            return
        sent = False
        if action.line_rate_hz is not None:
            self.scan.Scantime = 0.5 / float(action.line_rate_hz)
            self._check_rate(action.line_rate_hz)
            sent = True
        if action.speed is not None:
            self._say("speed profile within the line ignored: the instrument scans at constant speed")
        for name, value in (action.gains or {}).items():
            why = self._set_loop(name, float(value))
            if why:
                self._say(f"{name} = {value:g} not set: {why}")
            else:
                sent = True
        if sent:
            self._sent_at = int(self.scan.Currentline) if self._started else 0             # U4

    def _set_loop(self, name: str, value: float) -> str | None:
        """Send one loop setting, or the reason why not. All names from [manual]."""
        if name in ("Ki", "Kp"):
            if self.gain_factors is None:
                return "no gain_factors: the simulator's gains have other units than the instrument's"
            gain = value * self.gain_factors[name == "Kp"]
            if not 0 <= gain <= GAIN_MAX:
                return f"gain {gain:g} is outside 0 to {GAIN_MAX:g}"
            setattr(self.control, "IGain" if name == "Ki" else "PGain", gain)
            return None
        if name == "setpoint_nm":
            if self.spring is None:
                return "the spring constant is not known"
            if self.app.OperatingMode.OperatingMode != STATIC_AFM or self.control.SetPointForceUnitMode != NEWTON:
                return "the setpoint is a force in N only in static mode with that unit chosen"
            self.control.SetPoint = value * 1e-9 * self.spring
            return None
        return "the instrument has no such setting"

    def _wait(self, k: int) -> bool:
        """Until line k is complete. False: the scan was stopped before that."""
        last, since = None, time.monotonic()
        while True:
            running, paused, current = self.scan.IsScanning, self.scan.IsPaused, self.scan.Currentline    # in this order
            if current > k or (not running and not paused and k == self.header.n_lines - 1 and current >= k):
                return True                               # U1
            if not running and not paused:
                return False
            if current != last or paused:                 # progress, or a person pressed pause: wait on
                last, since = current, time.monotonic()
            if time.monotonic() - since > self.timeout_s + 4 * float(self.scan.Scantime):
                raise TimeoutError(f"no new scan line after line {current}")
            time.sleep(self.poll_s)


def instrument_scene(app, tip_exchanged: Callable[[int], None], **settings) -> Callable[[int], NanosurfWorld]:
    """`make_world` for `run_session`. After a command "exchange_tip" the runner asks for world i = 1, 2, ...:
    `tip_exchanged(i)` must then block until a person has changed the tip and approached again, or raise."""
    def make_world(i: int) -> NanosurfWorld:
        if i:
            tip_exchanged(i)
        return NanosurfWorld(app, scan_id=f"nanosurf-{i}", **settings)

    return make_world


# ----------------------------------------------------------------------------------------------------------
# self-check against a fake that knows only the documented names
# ----------------------------------------------------------------------------------------------------------
class _Part:
    """Refuses every name that is not listed, as a COM object would."""
    names: tuple = ()

    def __setattr__(self, name, value):
        if not name.startswith("_") and name not in self.names:
            raise AttributeError(name)
        object.__setattr__(self, name, value)


class _FakeScan(_Part):
    names = ("Points", "Lines", "ImageWidth", "ImageHeight", "Scantime", "Measuremode")

    def __init__(self, topography, deflection, sep=";"):
        self._rows, self._sep, self._at, self._state, self._polls = (deflection, topography), sep, 0, "idle", 0
        self._calls, self._stuck, self._stop_at = [], False, None
        self.Points = self.Lines = 2
        self.ImageWidth = self.ImageHeight = self.Scantime = 1.0
        self.Measuremode = 1

    def ImageSize(self, width, height):
        self.ImageWidth, self.ImageHeight = width, height

    def StartFrameUp(self):
        self._calls.append("StartFrameUp")
        if self._state != "paused":
            self._at = 0
        self._state = "scanning"

    def Pause(self):
        self._calls.append("Pause")
        self._state = "paused"

    def Stop(self):
        self._calls.append("Stop")
        self._state = "idle"

    IsScanning = property(lambda self: self._state == "scanning")
    IsPaused = property(lambda self: self._state == "paused")

    @property
    def Currentline(self):                                # a line takes three looks
        if self._state == "scanning" and not self._stuck:
            self._polls += 1
            if self._polls % 3 == 0:
                if self._at == self.Lines - 1 or self._at == self._stop_at:
                    self._state = "idle"
                else:
                    self._at += 1
        return self._at

    def GetLine(self, group, channel, line, data_filter, conversion):
        assert (data_filter, conversion) == (0, 1) and self.Measuremode == 3
        assert line < self._at or self._state == "idle", "read before the line was complete"
        text = self._sep.join(repr(float(v)) for v in self._rows[channel][group][line])
        return text.replace(".", ",") if self._sep == ";" else text


class _FakeControl(_Part):
    names = ("SetPoint", "PGain", "IGain", "SetPointForceUnitMode")

    def __init__(self):
        self.SetPoint, self.PGain, self.IGain, self.SetPointForceUnitMode = 1e-8, 10.0, 20.0, 2


class _FakeMode(_Part):
    names = ("OperatingMode",)

    def __init__(self):
        self.OperatingMode = 2


class _FakeApp:
    """Heights and errors in nm, arrays (2 directions, lines, points); the fake gives out metres and volts."""
    def __init__(self, heights, errors, **kw):
        self.Scan = _FakeScan(np.asarray(heights) * 1e-9, np.asarray(errors) / 50.0 + 0.2, **kw)
        self.ZController, self.OperatingMode = _FakeControl(), _FakeMode()


def _raises(kind, f) -> bool:
    try:
        f()
    except kind:
        return True
    return False


def main() -> None:
    import tempfile
    from pathlib import Path

    from copilot.mcp.real import real_parts, real_scene
    from copilot.mcp.runner import run_session
    from copilot.viewer.scan_view import ScanView

    def to_error(volts):
        return 50.0 * (volts - 0.2)

    heights, errors = np.random.default_rng(0).normal(0, 5, (2, 2, 6, 8))
    size: dict = dict(n_lines=6, n_px=8, pixel_size_nm=2.0, line_rate_hz=2.0, poll_s=0.0)

    # every line once, both number formats, then None
    for sep in ";,":
        app = _FakeApp(heights, errors, sep=sep)
        w = NanosurfWorld(app, deflection_to_error_nm=to_error, **size)
        assert isinstance(w, c.World) and not app.Scan._calls, "nothing may move before the first step"
        recs = [w.step() for _ in range(6)]
        assert w.step() is None and [r.line for r in recs] == list(range(6))
        assert np.allclose([[r.height_trace for r in recs], [r.height_retrace for r in recs]], heights)
        assert np.allclose([[r.error_trace for r in recs], [r.error_retrace for r in recs]], errors)
        assert math.isclose(app.Scan.ImageWidth, 14e-9) and app.Scan.Scantime == 0.25 and recs[0].line_duration_s == 0.5
    print("lines read back in both number formats")

    # settings: speed, gains, setpoint, and what is refused
    app = _FakeApp(heights, errors)
    w = NanosurfWorld(app, spring_n_per_m=0.2, gain_factors=(0.5, 1000.0), retrace_reversed=True, **size)
    rec = w.step(c.Action(0, line_rate_hz=4.0, gains={"Ki": 3000.0, "Kp": 0.01, "setpoint_nm": 5.0}))
    assert np.allclose(rec.height_retrace, heights[1][0][::-1]) and rec.error_trace is None and rec.diag["line_rate_hz"] == 4.0
    assert (app.ZController.IGain, app.ZController.PGain) == (1500.0, 10.0) and not w.pop_messages()
    assert math.isclose(app.ZController.SetPoint, 1e-9)
    w.step(c.Action(1, speed=np.ones(8), gains={"Ki": 1e6}))
    app.OperatingMode.OperatingMode = 3                   # dynamic mode: the setpoint is a percentage there
    w.step(c.Action(2, gains={"setpoint_nm": 9.0}))
    assert len(w.pop_messages()) == 3 and app.ZController.IGain == 1500.0 and math.isclose(app.ZController.SetPoint, 1e-9)
    bare = NanosurfWorld(_FakeApp(heights, errors), **size)
    bare.step(c.Action(0, gains={"Ki": 3000.0, "setpoint_nm": 5.0}))
    assert len(bare.pop_messages()) == 2 and bare.control.IGain == 20.0 and bare.control.SetPoint == 1e-8
    print("speed, gains and setpoint sent; unsafe or meaningless ones refused with a message")

    # pause, stop, and trouble at the instrument
    w.pause()
    assert app.Scan.IsPaused and w.step().line == 3 and app.Scan._calls == ["StartFrameUp", "Pause", "StartFrameUp"]
    w.close(), w.close()
    assert app.Scan._calls[-1] == "Stop" and app.Scan._calls.count("Stop") == 1 and w.step() is None
    busy = _FakeApp(heights, errors)
    busy.Scan.StartFrameUp()
    other = NanosurfWorld(busy, **size)
    assert _raises(RuntimeError, other.step)
    other.close()
    assert busy.Scan.IsScanning, "somebody else's scan must not be stopped"
    stopped = _FakeApp(heights, errors)
    stopped.Scan._stop_at = 2
    w = NanosurfWorld(stopped, **size)
    assert w.step() and w.step() and w.step() is None, "an unfinished line must not be read"
    stuck = _FakeApp(heights, errors)
    stuck.Scan._stuck = True
    assert _raises(TimeoutError, NanosurfWorld(stuck, timeout_s=-0.9, **size).step)
    print("pause, stop, foreign scan, stop at the instrument and a stuck scan handled")

    # the same scan through the runner with the real judges: simulator directly, then its lines through the fake
    with tempfile.TemporaryDirectory(prefix="copilot_nanosurf_", ignore_cleanup_errors=True) as tmp:
        def run(name, make_world):
            make_estimator, quality, _ = real_parts()
            run_session(Path(tmp) / name, make_world, make_estimator, quality, planner=None, speedup=None, blind=True, hold_s=0.0)
            return ScanView.from_log(Path(tmp) / name / "scan_000.jsonl")

        scene = real_scene(seed=0)
        rows = []

        class Recorder:
            def __init__(self, world):
                self.world, self.header = world, world.header

            def step(self, action=None):
                rec = self.world.step(action)
                if rec is not None:
                    rows.append(((rec.height_trace, rec.height_retrace), (rec.error_trace, rec.error_retrace)))
                return rec

        direct = run("simulator", lambda i: Recorder(scene(i)))
        h = scene(0).header
        app = _FakeApp(*np.array(rows).transpose(1, 2, 0, 3))
        asked = []
        fake = run("fake", instrument_scene(app, asked.append, n_lines=h.n_lines, n_px=h.n_px, poll_s=0.0,
                                            deflection_to_error_nm=to_error,
                                            pixel_size_nm=h.pixel_size_nm, line_rate_hz=h.line_rate_hz))
    events = [(e.line, e.kind) for e in direct.events]
    assert events and events == [(e.line, e.kind) for e in fake.events] and not asked
    alarms = [q.line for q in direct.quality if q.alarm]
    assert alarms and alarms == [q.line for q in fake.quality if q.alarm]
    print(f"runner with the real judges: same {len(events)} tip event(s) {events} and the same "
          f"quality alarm (line {alarms[0]}) from the simulator and through the fake instrument, {len(rows)} lines")
    print("all checks passed (fake instrument only)")


if __name__ == "__main__":
    main()
