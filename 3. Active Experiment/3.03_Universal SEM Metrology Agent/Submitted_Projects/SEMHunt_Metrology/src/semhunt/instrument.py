"""The instrument protocol, the action and time budget, and the tracked instrument that stages use.

Every backend (the organizers' server, the offline stub, the public simulator page) offers the
same small surface as ``semtwin.Session``. Stages never talk to a backend directly: they get a
``Tracked`` instrument, which counts every write, refuses a write that would break a limit,
and records every call in the run trace.

Costs (from the API reference): ``set``, ``act`` and ``submit`` are one action each; ``wait``
costs instrument time and no action; ``schema``, ``get``, ``readouts``, ``state`` and ``image``
are free. The server performs the write that goes over a limit and ends the run at the next
one, so the tracker stops one step earlier and never lets a limit be reached by accident.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

import numpy as np

from . import physics as ph
from .trace import Trace


STALL_S = 8.0        # a call that takes longer than this is a stall of the server
STREAM_GRACE_S = 0.6  # how long a frame may lag behind its wait on the scan-line stream before image() is used
OVERLAP_DELAY_S = 0.03  # an overlapped wait leaves this long after the control write before it (see Tracked.overlap)
MARK_KEY = "brightness"  # every overlapped write moves this control by a multiple of MARK_STEP: its serial number
MARK_STEP = 1e-7         # far below anything an image shows (the control's unit is a percent of full scale)


class BudgetError(RuntimeError):
    """A call was refused locally because it would break a limit of the task."""


class StageBudgetError(BudgetError):
    """A stage asked for more actions than it was given."""


@dataclass
class Limits:
    """Limits of one run, from ``challenge(id)["budget"]``."""

    time_s: float = 600.0
    actions: int = 150
    attempts: int | None = 1
    #: actions kept back for the answer; ordinary writes cannot use them
    reserve_actions: int = 1
    #: fraction of the time limit that ordinary calls may use
    time_fraction: float = 0.92

    @classmethod
    def from_challenge(cls, ch: dict, **kw: Any) -> "Limits":
        b = ch.get("budget", {})
        return cls(time_s=float(b.get("time") or 600.0), actions=int(b.get("actions") or 150),
                   attempts=b.get("attempts"), **kw)


@dataclass
class Usage:
    actions: int = 0
    attempts: int = 0
    sim_s: float = 0.0
    waits: int = 0
    reads: int = 0
    images: int = 0
    #: seconds of wall clock spent inside backend calls
    call_wall_s: float = 0.0
    by_stage: dict[str, dict[str, float]] = field(default_factory=dict)


class Tracked:
    """Budget-enforcing, tracing front of an ``Instrument``.

    Args:
        inst: the backend.
        limits: limits of the task.
        trace: where every call is recorded.
        timing: ``"wall"``, ``"simulated"`` or ``"unknown"``: which clock the task counts.
        t0_wall: wall-clock time at which the run was opened (``time.monotonic()``).
    """

    def __init__(self, inst: Instrument, limits: Limits, trace: Trace, timing: str = "unknown",
                 t0_wall: float | None = None):
        self.inst, self.limits, self.trace, self.timing = inst, limits, trace, timing
        self.usage = Usage()
        self.t0_wall = time.monotonic() if t0_wall is None else t0_wall
        self.stage_name = "run"
        self._stage_cap: int | None = None
        self._stage_used = 0
        self.controls: dict[str, Any] = {}     # last known control values (SI)
        self.ro: dict[str, Any] = {}           # last read-outs
        self.server_run: dict[str, Any] = {}   # last ``run`` block the server reported
        self._run_seen_at = time.monotonic()
        self.touch_alarms_seen = 0
        self.stalls, self.unseen_stall = 0, False
        self.stream = None                     # a stream.FrameStream, set by the harness for runs on the server
        self.stream_frames = self.stream_misses = 0
        self.stream_check, self.stream_diffs = False, []
        self.sent: dict[str, Any] = {}         # every control this run has written, with its latest value
        # Overlapped writes. The server's clock counts the time between our calls, so a control write followed by a
        # wait costs two round trips. With ``overlap`` on, ``set`` sends the write in the background and returns at
        # once; a ``wait`` that follows is sent OVERLAP_DELAY_S later, without waiting for the write's reply (measured
        # on practice: 0.37 s -> 0.15 s of counted time per pair). The server does NOT keep the two in order: in
        # about one pair in ten the wait scans first and the write lands after it, and the wait's reply shows the new
        # controls all the same. What does tell is the scan-line stream: every chunk carries the settings its rows
        # were scanned with. So each overlapped write also moves MARK_KEY by its serial number times MARK_STEP, and
        # the wait counts only if every chunk scanned during it carries that value; otherwise it is repeated, now
        # with the write's reply in hand. Needs the stream; every other call first reads the write's reply.
        self.overlap = False
        self._pending: dict | None = None
        self.overlapped = self.overtaken = self.unverified = 0
        self._mark_n = 0
        self._mark_base: float | None = None
        self.clock_log: list[tuple] = []       # (our wall, server wall_used, actions, calls) after each wait

    # ---- bookkeeping ---------------------------------------------------------------------------------

    def wall_used(self) -> float:
        return time.monotonic() - self.t0_wall

    def time_used(self) -> float:
        """Time that counts against the limit, as far as it is known locally."""
        if self.server_run.get("time_used") is not None and self.timing != "unknown":
            # the server's number plus what has passed since it was reported
            base = float(self.server_run["time_used"])
            if self.timing == "wall":
                return base + (time.monotonic() - self._run_seen_at)
            return max(base, self.usage.sim_s)
        if self.timing == "wall":
            return self.wall_used()
        if self.timing == "simulated":
            return self.usage.sim_s
        return max(self.wall_used(), self.usage.sim_s)      # unknown: assume the worse of the two

    def actions_left(self, for_answer: bool = False) -> int:
        cap = self.limits.actions - (0 if for_answer else self.limits.reserve_actions)
        return cap - self.usage.actions

    def stage_actions_left(self) -> int:
        left = self.actions_left()
        if self._stage_cap is not None:
            left = min(left, self._stage_cap - self._stage_used)
        return left

    def time_left(self) -> float:
        return self.limits.time_s * self.limits.time_fraction - self.time_used()

    def _note_run(self, reply: dict) -> None:
        run = reply.get("run") if isinstance(reply, dict) else None
        if not isinstance(run, dict):
            return
        self.server_run, self._run_seen_at = run, time.monotonic()
        if run.get("timing") in ("wall", "simulated") and self.timing != run["timing"]:
            self.trace.decision(self.stage_name, f"server reports timing={run['timing']} (was {self.timing})")
            self.timing = run["timing"]
        srv = run.get("actions_used")
        if isinstance(srv, int) and srv != self.usage.actions:
            self.trace.decision(self.stage_name, "action count differs from the server: adopting the server's",
                                local=self.usage.actions, server=srv)
            self.usage.actions = max(self.usage.actions, srv)
        if isinstance(run.get("sim_used"), (int, float)):
            self.usage.sim_s = max(self.usage.sim_s, float(run["sim_used"]))
        if isinstance(run.get("attempts_used"), int):
            self.usage.attempts = max(self.usage.attempts, run["attempts_used"])

    def _note_state(self, reply: dict) -> None:
        if not isinstance(reply, dict):
            return
        if isinstance(reply.get("controls"), dict):
            self.controls.update(reply["controls"])
        ro = reply.get("readouts")
        if isinstance(ro, dict):
            self._note_ro(ro)
        self._note_run(reply)

    def _note_ro(self, ro: dict) -> None:
        if ro.get("touchAlarm") and not self.ro.get("touchAlarm"):
            self.touch_alarms_seen += 1
            self.trace.decision(self.stage_name, "TOUCH ALARM read-out is on", wd=ro.get("stage", {}).get("wd"))
        self.ro = ro

    def _stage_stats(self) -> dict[str, float]:
        return self.usage.by_stage.setdefault(self.stage_name, {"actions": 0, "sim_s": 0.0, "wall_s": 0.0,
                                                                "waits": 0, "images": 0})

    def _call(self, kind: str, fn, cost: int, detail: dict) -> Any:
        t = time.monotonic()
        err = None
        try:
            out = fn()
            return out
        except Exception as e:            # recorded, then re-raised
            err = repr(e)
            raise
        finally:
            dt = time.monotonic() - t
            self.usage.call_wall_s += dt
            if dt > STALL_S:
                # a stalled call: the server may have replaced the engine page (see Scope.restore); a wait or a
                # state read tells, as its reply carries the read-outs
                self.stalls += 1
                self.unseen_stall = kind not in ("wait", "state", "readouts")
            elif kind in ("wait", "state", "readouts"):
                self.unseen_stall = False
            self._stage_stats()["wall_s"] += dt
            self.trace.call(kind=kind, stage=self.stage_name, cost=cost, latency_s=dt, detail=detail, error=err,
                            actions_used=self.usage.actions, sim_s=self.usage.sim_s, wall_s=self.wall_used())

    def _charge_action(self, what: str, for_answer: bool = False) -> None:
        if self.actions_left(for_answer=for_answer) < 1:
            raise BudgetError(f"refused {what}: {self.usage.actions} of {self.limits.actions} actions used"
                              + ("" if for_answer else f" ({self.limits.reserve_actions} kept for the answer)"))
        if not for_answer and self._stage_cap is not None and self._stage_used >= self._stage_cap:
            raise StageBudgetError(f"refused {what}: stage '{self.stage_name}' used its {self._stage_cap} actions")
        if not for_answer and self.time_left() <= 0:
            raise BudgetError(f"refused {what}: {self.time_used():.1f} s of {self.limits.time_s:.0f} s used")
        self.usage.actions += 1
        self._stage_used += 1
        self._stage_stats()["actions"] += 1

    @contextmanager
    def stage(self, name: str, max_actions: int | None = None) -> Iterator["Tracked"]:
        """Run a block as a named stage with its own action allowance."""
        prev = (self.stage_name, self._stage_cap, self._stage_used)
        self.stage_name, self._stage_cap, self._stage_used = name, max_actions, 0
        a0, s0, w0 = self.usage.actions, self.usage.sim_s, self.wall_used()
        self.trace.decision(name, "stage begins", max_actions=max_actions, actions_used=a0)
        try:
            yield self
        finally:
            self.trace.decision(name, "stage ends", actions=self.usage.actions - a0, sim_s=round(self.usage.sim_s - s0, 3),
                                wall_s=round(self.wall_used() - w0, 3))
            used_here = self._stage_used
            self.stage_name, self._stage_cap, self._stage_used = prev
            self._stage_used += used_here      # a nested stage also uses its parent's allowance

    # ---- writes (one action each) ---------------------------------------------------------------------

    def set(self, why: str = "", **values: Any) -> dict:
        """Set up to 64 controls in one action. Returns ``{'ok', 'applied', 'errors'}``."""
        if not values:
            return {"ok": True, "applied": {}, "errors": {}}
        if len(values) > ph.MAX_KEYS_PER_SET:
            raise ValueError(f"a set carries at most {ph.MAX_KEYS_PER_SET} controls")
        clean = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v)
                 for k, v in values.items()}
        self.settle()
        self._charge_action(f"set {sorted(clean)}")
        if MARK_KEY in clean:
            self._mark_base = float(clean[MARK_KEY])
        if self.overlap and self._stream_live():
            if self._mark_base is None:
                self._mark_base = float(self.controls.get(MARK_KEY, 0.0) or 0.0)
            self._mark_n += 1
            clean[MARK_KEY] = self._mark_base + self._mark_n * MARK_STEP
            p: dict = {"clean": clean, "why": why, "stage": self.stage_name, "t": time.monotonic(), "go": threading.Event(), "box": {},
                       "mark": clean[MARK_KEY]}

            def run() -> None:
                p["t_sent"] = time.monotonic()
                p["go"].set()
                try:
                    p["box"]["out"] = self.inst.set(**clean)
                except BaseException as e:      # handed to the caller of the next call
                    p["box"]["err"] = e
                p["dt"] = time.monotonic() - p["t"]

            p["thread"] = threading.Thread(target=run, daemon=True)
            self._pending = p
            self.controls.update(clean)
            self.sent.update(clean)
            p["thread"].start()
            return {"ok": True, "applied": {}, "errors": {}, "pending": True}
        out = self._call("set", lambda: self.inst.set(**clean), 1, {"why": why, "values": clean})
        applied = out.get("applied", {}) if isinstance(out, dict) else {}
        self.controls.update(clean)
        self.sent.update(clean)
        self.controls.update(applied)
        if isinstance(out, dict) and out.get("errors"):
            self.trace.decision(self.stage_name, "set reported errors", errors=out["errors"])
        return out

    def _stream_live(self) -> bool:
        st = self.stream
        return st is not None and st.connected.is_set() and getattr(st, "error", None) is None

    def _marks(self, t0, t1, mark: float) -> str:
        """'fresh': every chunk scanned in (t0, t1] carries ``mark``; 'stale': one does not; 'unknown': the stream
        does not say (not connected, behind, or nothing was scanned)."""
        if not self._stream_live() or t1 is None:
            return "unknown"
        m = self.stream.marks_between(-1.0 if t0 is None else float(t0), float(t1), STREAM_GRACE_S)
        if not m:
            return "unknown"
        return "fresh" if all(v is not None and abs(v - mark) < 0.25 * MARK_STEP for v in m) else "stale"

    def settle(self, swallow: bool = False) -> dict | None:
        """Read the reply of a control write that is still under way (``overlap``). Raises what the write raised,
        unless ``swallow``. Returns the pending record (with ``want``: the values the server holds now), or None."""
        p, self._pending = self._pending, None
        if p is None:
            return None
        p["thread"].join()
        dt = p.get("dt", time.monotonic() - p["t"])
        err = p["box"].get("err")
        self.usage.call_wall_s += dt
        if dt > STALL_S:
            self.stalls += 1
            self.unseen_stall = True
        self.usage.by_stage.setdefault(p["stage"], {"actions": 0, "sim_s": 0.0, "wall_s": 0.0, "waits": 0, "images": 0})["wall_s"] += dt
        self.trace.call(kind="set", stage=p["stage"], cost=1, latency_s=dt, detail={"why": p["why"], "values": p["clean"], "overlapped": True},
                        error=repr(err) if err is not None else None, actions_used=self.usage.actions, sim_s=self.usage.sim_s,
                        wall_s=self.wall_used())
        if err is not None:
            if swallow:
                return None
            raise err
        out = p["box"].get("out")
        applied = out.get("applied", {}) if isinstance(out, dict) else {}
        self.controls.update(applied)
        if isinstance(out, dict) and out.get("errors"):
            self.trace.decision(p["stage"], "set reported errors", errors=out["errors"])
        p["want"] = {**p["clean"], **applied}
        return p

    def act(self, name: str, why: str = "") -> dict:
        self.settle()
        self._charge_action(f"act {name}")
        return self._call("act", lambda: self.inst.act(name), 1, {"why": why, "name": name})

    def submit(self, why: str = "", **answer: float) -> dict:
        """Send the answer. Uses the reserved action; refuses when no attempt is left."""
        self.settle()
        if self.limits.attempts is not None and self.usage.attempts >= self.limits.attempts:
            raise BudgetError(f"refused submit: {self.usage.attempts} of {self.limits.attempts} answers used")
        self._charge_action("submit", for_answer=True)
        self.usage.attempts += 1
        scale = float(getattr(self, "answer_scale", 1.0))
        if scale != 1.0:                 # the description asks for another unit than SI (planner.Plan.scale)
            answer = {k: float(v) * scale for k, v in answer.items()}
        out = self._call("submit", lambda: self.inst.submit(**answer), 1, {"why": why, "answer": answer})
        self.trace.decision(self.stage_name, "server verdict", verdict=out)
        return out

    # ---- time (no action) ------------------------------------------------------------------------------

    def wait(self, seconds: float, why: str = "") -> dict:
        seconds = float(min(max(seconds, 0.001), ph.WAIT_MAX_S))
        if self.timing != "wall" and self.usage.sim_s + seconds > self.limits.time_s * self.limits.time_fraction:
            raise BudgetError(f"refused wait({seconds:.2f}): {self.usage.sim_s:.1f} s of instrument time used")
        p = self._pending
        if p is None:
            out = self._call("wait", lambda: self.inst.wait(seconds), 0, {"why": why, "seconds": seconds})
        else:
            # the write before this wait is still under way: send the wait behind it, then read both replies
            t0 = self.ro.get("t")
            p["go"].wait(2.0)
            gap = OVERLAP_DELAY_S - (time.monotonic() - p.get("t_sent", p["t"]))
            if gap > 0:
                time.sleep(gap)
            try:
                out = self._call("wait", lambda: self.inst.wait(seconds), 0, {"why": why, "seconds": seconds, "overlapped": True})
            except BaseException:
                self.settle(swallow=True)
                raise
            p = self.settle()
            self.overlapped += 1
            mark = p["mark"]

            def clock(reply):
                return (reply.get("t", (reply.get("readouts") or {}).get("t")) if isinstance(reply, dict) else None)

            seen = self._marks(t0, clock(out), mark)
            if seen != "fresh":
                # 'stale': the wait scanned before the write landed. 'unknown': the stream cannot say. Either way the
                # write's reply is in hand now, so a wait sent from here follows it.
                if seen == "stale":
                    self.overtaken += 1
                else:
                    self.unverified += 1
                    if self.unverified >= 2:
                        self.overlap = False
                self.trace.decision(self.stage_name, "an overlapped wait did not show the write before it: waiting again",
                                    stream=seen, overlap_stays_on=self.overlap)
                self.usage.sim_s += seconds
                self._note_state(out)
                t0 = clock(out)
                out = self._call("wait", lambda: self.inst.wait(seconds), 0, {"why": why + " (again)", "seconds": seconds})
                if self._marks(t0, clock(out), mark) == "stale":
                    # the write itself is missing from the instrument: send it once more, in order, and wait
                    self.trace.decision(self.stage_name, "the control write is missing on the instrument: written again", controls=sorted(p["clean"]))
                    self._charge_action(f"set {sorted(p['clean'])}")
                    self._call("set", lambda: self.inst.set(**p["clean"]), 1, {"why": p["why"] + " (again)", "values": p["clean"]})
                    self.usage.sim_s += seconds
                    self._note_state(out)
                    t0 = clock(out)
                    out = self._call("wait", lambda: self.inst.wait(seconds), 0, {"why": why + " (third)", "seconds": seconds})
                    if self._marks(t0, clock(out), mark) == "stale":
                        raise RuntimeError("the instrument does not take the control write: " + ", ".join(sorted(p["clean"])))
        self.usage.sim_s += seconds
        self.usage.waits += 1
        st = self._stage_stats()
        st["sim_s"] += seconds
        st["waits"] += 1
        self._note_state(out)
        if isinstance(self.server_run, dict) and self.server_run.get("wall_used") is not None:
            # the server's clock against ours, after every wait: shows what the server counts
            self.clock_log.append((round(self.wall_used(), 3), round(float(self.server_run["wall_used"]), 3), self.usage.actions,
                                   self.usage.waits + self.usage.images + self.usage.reads + self.usage.actions))
        return out

    # ---- reads (free) ----------------------------------------------------------------------------------

    def readouts(self) -> dict:
        self.settle()
        self.usage.reads += 1
        ro = self._call("readouts", self.inst.readouts, 0, {})
        self._note_ro(ro)
        self.trace.readouts(ro)
        return ro

    def state(self) -> dict:
        self.settle()
        self.usage.reads += 1
        st = self._call("state", self.inst.state, 0, {})
        self._note_state(st)
        self.trace.readouts(st.get("readouts", {}), controls=st.get("controls"), run=st.get("run"))
        return st

    def get(self) -> dict:
        self.settle()
        self.usage.reads += 1
        c = self._call("get", self.inst.get, 0, {})
        self.controls.update(c)
        return c

    def schema(self) -> dict:
        self.settle()
        self.usage.reads += 1
        return self._call("schema", self.inst.schema, 0, {})

    def image(self, why: str = "") -> np.ndarray:
        self.settle()
        self.usage.images += 1
        self._stage_stats()["images"] += 1
        img = self._call("image", self.inst.image, 0, {"why": why})
        self.trace.frame(img, stage=self.stage_name, why=why, controls=self.controls, readouts=self.ro)
        return img

    # ---- compound helpers ------------------------------------------------------------------------------

    def frame_time(self) -> float:
        """Time of one frame with the current settings: the read-out if fresh, else the public formula."""
        c = self.controls
        try:
            return ph.frame_time_s(float(c["dwell"]), str(c.get("res", "1024x768")), bool(c.get("reduced", False)),
                                   float(c.get("rsize", 25)))
        except (KeyError, TypeError, ValueError):
            return float(self.ro.get("frameTime", 1.3))

    def frame(self, why: str = "", margin: float = 0.05, frames: float = 1.0) -> tuple[np.ndarray, dict]:
        """Scan one fresh frame with the current settings and return (image, read-outs).

        Two calls: ``wait`` (whose reply carries the read-outs) and ``image``. The starter client's
        ``acquire`` makes three.
        """
        dt = self.frame_time() * frames + margin
        # the engine advances in 50 ms ticks: round up so that the whole frame is scanned
        dt = np.ceil(dt / ph.ENGINE_TICK_S - 1e-9) * ph.ENGINE_TICK_S
        t_before = self.ro.get("t")
        out = self.wait(float(dt), why=f"frame: {why}")
        ro = out.get("readouts") or self.ro
        if "frameTime" in ro and ro["frameTime"] * frames > dt + 1e-6:
            # the formula was wrong for these settings: scan the remainder
            self.trace.decision(self.stage_name, "frame time read-out exceeds the estimate: waiting for the rest",
                                estimate=float(dt), readout=ro["frameTime"])
            out = self.wait(float(ro["frameTime"] * frames - dt + margin), why="frame remainder")
            ro = out.get("readouts") or ro
        img = self._stream_frame(t_before, ro.get("t"), why)
        if img is not None:
            return img, ro
        return self.image(why), ro

    def _stream_frame(self, t_before, t_after, why: str):
        """The frame of the wait that just ended, from the scan-line stream, or None (then ``image`` is called)."""
        st = self.stream
        c = self.controls
        if st is None or t_before is None or t_after is None or str(c.get("res", "1024x768")) != "1024x768" or c.get("reduced"):
            return None
        t = time.monotonic()
        img = st.frame_since(float(t_before), float(t_after), STREAM_GRACE_S)
        dt = time.monotonic() - t
        self.usage.call_wall_s += dt
        if img is None:
            self.stream_misses += 1
            self.trace.call(kind="stream-miss", stage=self.stage_name, cost=0, latency_s=dt, detail={"why": why, "error": st.error,
                            "msgs": st.n_msgs}, error=None, actions_used=self.usage.actions, sim_s=self.usage.sim_s, wall_s=self.wall_used())
            if self.stream_misses >= 2 and self.stream_frames == 0:
                self.stream = None             # it does not work here: stop waiting for it
            return None
        if self.stream_check:                  # practice only: is the streamed frame the frame that image() gives?
            ref = np.asarray(self.inst.image())
            if ref.shape != img.shape:
                self.stream_diffs.append({"shape": list(ref.shape)})
            else:
                d = np.abs(ref.astype(np.int64) - img.astype(np.int64))
                rows = np.nonzero(d.max(axis=1))[0]
                self.stream_diffs.append({"max": int(d.max()), "rows": int(len(rows)), "first": int(rows[0]) if len(rows) else None,
                                          "last": int(rows[-1]) if len(rows) else None, "row_t_min": float(st.row_t.min()),
                                          "row_t_argmin": int(st.row_t.argmin()), "t": [float(t_before), float(t_after)],
                                          "ro_frame": (self.ro.get("scan") or {}).get("frame"), "progress": (self.ro.get("scan") or {}).get("progress")})
        self.stream_frames += 1
        self.usage.images += 1
        self._stage_stats()["images"] += 1
        self.trace.call(kind="stream", stage=self.stage_name, cost=0, latency_s=dt, detail={"why": why}, error=None,
                        actions_used=self.usage.actions, sim_s=self.usage.sim_s, wall_s=self.wall_used())
        self.trace.frame(img, stage=self.stage_name, why=why, controls=self.controls, readouts=self.ro)
        return img

    def summary(self) -> dict:
        return {"actions_used": self.usage.actions, "actions_limit": self.limits.actions,
                "attempts_used": self.usage.attempts, "sim_s": round(self.usage.sim_s, 3),
                "wall_s": round(self.wall_used(), 3), "call_wall_s": round(self.usage.call_wall_s, 3),
                "timing": self.timing, "time_used": round(self.time_used(), 3), "time_limit": self.limits.time_s,
                "waits": self.usage.waits, "images": self.usage.images, "reads": self.usage.reads,
                "touch_alarms_seen": self.touch_alarms_seen, "server_run": self.server_run, "clock_log": self.clock_log,
                "stream_frames": self.stream_frames, "stream_misses": self.stream_misses, "stream_diffs": self.stream_diffs,
                "overlapped": self.overlapped, "overtaken": self.overtaken, "unverified": self.unverified,
                "by_stage": self.usage.by_stage}
