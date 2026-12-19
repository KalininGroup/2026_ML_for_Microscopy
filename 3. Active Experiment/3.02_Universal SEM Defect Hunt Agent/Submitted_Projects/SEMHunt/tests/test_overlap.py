"""Overlapped control writes (Tracked.overlap): a wait sent behind a write whose reply has not come back yet, and
checked against the settings that the scan-line stream reports for the rows it scanned."""
import threading
import time

import numpy as np
import pytest

from semhunt.instrument import MARK_KEY, MARK_STEP, Limits, Tracked
from semhunt.trace import Trace


class Slow:
    """An instrument served by one lock, as the engine page serves one call at a time. ``set_delay`` holds a write
    back before it takes the lock, so a wait sent 30 ms later overtakes it, as the real server does now and then.
    ``lose`` drops that many writes while still answering ok. Doubles as its own stream: ``marks`` is the brightness
    every wait scanned with."""

    def __init__(self, set_delay=0.0, fail_set=False, lose=0, stream=True):
        self.c = {"mag": 100.0, "dwell": 1e-6, "res": "1024x768", "reduced": False, "rsize": 25, MARK_KEY: 10.0}
        self.lock, self.t, self.set_delay, self.fail_set, self.lose = threading.Lock(), 0.0, set_delay, fail_set, lose
        self.log, self.marks = [], []
        self.connected, self.error, self.silent = threading.Event(), None, not stream
        self.connected.set()

    def set(self, **v):
        time.sleep(self.set_delay)
        self.set_delay = 0.0                                             # only the first write is held back
        with self.lock:
            if self.fail_set:
                raise RuntimeError("write failed")
            time.sleep(0.05)
            v = {k: (min(x, 5000.0) if k == "mag" else x) for k, x in v.items()}      # the server clamps
            if self.lose > 0:
                self.lose -= 1
            else:
                self.c.update(v)
            self.log.append(("set", {k: x for k, x in v.items() if k != MARK_KEY}))
            return {"ok": True, "applied": v, "errors": {}}

    def wait(self, s):
        with self.lock:
            self.t += s
            self.marks.append((self.t, self.c[MARK_KEY]))
            self.log.append(("wait", self.c["mag"]))
            return {"ok": True, "t": self.t, "readouts": {"t": self.t, "frameTime": 1.3}, "controls": dict(self.c)}

    def state(self):
        with self.lock:
            return {"readouts": {"t": self.t}, "controls": dict(self.c)}

    def marks_between(self, t0, t1, timeout=0.6):
        return None if self.silent else [m for t, m in self.marks if t0 + 1e-9 < t <= t1 + 1e-6]

    def image(self): return np.zeros((768, 1024), np.uint16)
    def submit(self, **a): return {"correct": True}


def tracked(inst, overlap=True, stream=True):
    t = Tracked(inst, Limits(), Trace(None), timing="wall")
    t.overlap = overlap
    t.stream = inst if stream else None
    t.state()
    return t


def test_wait_follows_the_write_and_is_sent_before_its_reply():
    inst = Slow()
    t = tracked(inst)
    t0 = time.monotonic()
    out = t.set(mag=2000.0)
    assert out.get("pending") and time.monotonic() - t0 < 0.03          # returned without the reply
    assert t.controls["mag"] == 2000.0                                   # known at once
    r = t.wait(0.5)
    assert r["controls"]["mag"] == 2000.0
    assert inst.log == [("set", {"mag": 2000.0}), ("wait", 2000.0)]
    assert (t.overlapped, t.overtaken, t.usage.actions, t.usage.waits) == (1, 0, 1, 1)
    assert inst.c[MARK_KEY] == pytest.approx(10.0 + MARK_STEP, abs=MARK_STEP / 10)      # the serial number rode along


def test_a_wait_that_overtakes_the_write_is_repeated():
    inst = Slow(set_delay=0.15)
    t = tracked(inst)
    t.set(mag=2000.0)
    r = t.wait(0.5)
    assert [x[0] for x in inst.log] == ["wait", "set", "wait"]
    assert inst.log[0][1] == 100.0 and r["controls"]["mag"] == 2000.0   # the frame that is used saw the new setting
    assert (t.overlapped, t.overtaken) == (1, 1)
    assert t.usage.sim_s == pytest.approx(1.0)
    t.set(mag=3000.0)                                                    # the next pair is in order again
    t.wait(0.5)
    assert (t.overlapped, t.overtaken) == (2, 1)


def test_a_write_that_the_instrument_lost_is_written_again():
    inst = Slow(lose=1)
    t = tracked(inst)
    t.set(mag=2000.0)
    r = t.wait(0.5)
    assert [x[0] for x in inst.log] == ["set", "wait", "wait", "set", "wait"]
    assert r["controls"]["mag"] == 2000.0 and t.usage.actions == 2
    with pytest.raises(RuntimeError):
        bad = tracked(Slow(lose=5))
        bad.set(mag=2000.0)
        bad.wait(0.5)


def test_the_solver_own_brightness_is_kept_under_the_serial_number():
    inst = Slow()
    t = tracked(inst)
    t.set(mag=300.0, **{MARK_KEY: -20.0})
    t.wait(0.5)
    t.set(mag=400.0)
    t.wait(0.5)
    assert inst.c[MARK_KEY] == pytest.approx(-20.0 + 2 * MARK_STEP, abs=MARK_STEP / 10)
    assert t.overtaken == 0


def test_without_a_stream_writes_are_not_overlapped():
    inst = Slow()
    t = tracked(inst, stream=False)
    out = t.set(mag=2000.0)
    assert out["applied"] == {"mag": 2000.0} and t._pending is None
    t.wait(0.5)
    assert (t.overlapped, t.overtaken) == (0, 0) and inst.c[MARK_KEY] == 10.0


def test_a_stream_that_cannot_tell_switches_overlap_off():
    inst = Slow(stream=False)                                            # connected, but it never has the chunks
    t = tracked(inst)
    for mag in (300.0, 400.0, 500.0):
        t.set(mag=mag)
        t.wait(0.5)
    assert t.unverified == 2 and t.overlap is False and t.overlapped == 2
    assert [x for x in inst.log if x[0] == "wait"] == [("wait", 300.0)] * 2 + [("wait", 400.0)] * 2 + [("wait", 500.0)]


def test_other_calls_read_the_write_first_and_errors_surface():
    inst = Slow()
    t = tracked(inst)
    t.set(mag=300.0)
    assert t.state()["controls"]["mag"] == 300.0
    t.set(mag=400.0)
    t.set(mag=500.0)                                                     # two writes in a row stay in order
    t.submit(value=1.0)
    assert [x for x in inst.log if x[0] == "set"] == [("set", {"mag": 300.0}), ("set", {"mag": 400.0}), ("set", {"mag": 500.0})]
    bad = tracked(Slow(fail_set=True))
    bad.set(mag=300.0)
    with pytest.raises(RuntimeError):
        bad.wait(0.5)
    assert bad._pending is None


def test_without_overlap_nothing_changes():
    inst = Slow()
    t = tracked(inst, overlap=False)
    out = t.set(mag=2000.0)
    assert out["applied"] == {"mag": 2000.0} and t._pending is None
    t.wait(0.5)
    assert (t.overlapped, t.overtaken) == (0, 0) and inst.c[MARK_KEY] == 10.0
