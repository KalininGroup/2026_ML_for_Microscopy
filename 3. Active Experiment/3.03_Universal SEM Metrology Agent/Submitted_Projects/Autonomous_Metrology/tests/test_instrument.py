import numpy as np
import pytest

from microscopy import config
from microscopy.instrument import Instrument, RunBudgetSpent, TouchAlarmRisk
from microscopy.instrument.fake import FakeTwinError


class FakeSession:
    def __init__(self):
        self.ro = {"wdMin": 1e-3, "touchAlarm": False, "probeCurrent": 1e-10, "frameTime": 0.5}

    def readouts(self):
        return dict(self.ro)

    def acquire(self):
        return np.zeros((768, 1024), np.uint16), dict(self.ro)

    def set(self, **values):
        return {"ok": True, "applied": values}

    def submit(self, **answer):
        return {"correct": True}


def test_ledger_tracks_images_and_dose():
    inst = Instrument(FakeSession(), max_rps=1000)
    inst.acquire()
    inst.acquire()
    assert inst.ledger.images == 2
    assert inst.ledger.dose_est_C == pytest.approx(1e-10)


def test_touch_guard_blocks_low_wd():
    inst = Instrument(FakeSession(), max_rps=1000)
    with pytest.raises(TouchAlarmRisk):
        inst.set(wd=1.05e-3)
    inst.set(wd=5e-3)  # comfortably above wdMin
    assert inst.ledger.writes == 1


def test_stage_limits():
    inst = Instrument(FakeSession(), max_rps=1000)
    with pytest.raises(ValueError):
        inst.move_to(1e-3, 0)


def test_touch_alarm_counted_once_per_onset():
    fs = FakeSession()
    inst = Instrument(fs, max_rps=1000)
    fs.ro["touchAlarm"] = True
    inst.readouts()
    inst.readouts()
    assert inst.ledger.touch_alarms == 1


class SimClockSession(FakeSession):
    """Simulated clock: Instrument.acquire skips the /readouts call when it knows the frame time."""

    def __init__(self):
        super().__init__()
        self.clock = {"mode": "simulated", "scale": 1.0}
        self.calls: list[tuple] = []

    def readouts(self):
        self.calls.append(("readouts",))
        return dict(self.ro)

    def wait(self, seconds):
        self.calls.append(("wait", round(seconds, 3)))
        return {"ok": True, "readouts": dict(self.ro)}

    def image(self):
        self.calls.append(("image",))
        return np.zeros((768, 1024), np.uint16)

    def set(self, **values):
        if "res" in values:
            self.ro["frameTime"] = 2.0
        return super().set(**values)


def test_simulated_acquire_reads_frame_time_once():
    s = SimClockSession()
    inst = Instrument(s, max_rps=1000)
    inst.acquire()
    inst.set(focus=0.01)  # cannot change the frame time
    inst.acquire()
    assert s.calls == [("readouts",), ("wait", 0.55), ("image",), ("wait", 0.55), ("image",)]
    assert inst.ledger.requests == 3 and inst.ledger.images == 2


def test_simulated_acquire_rereads_after_scan_change():
    s = SimClockSession()
    inst = Instrument(s, max_rps=1000)
    inst.acquire()
    s.calls.clear()
    inst.set(res="1024x768")  # may change the frame time: forget it
    inst.acquire()
    assert s.calls == [("readouts",), ("wait", 2.05), ("image",)]


def test_simulated_acquire_waits_out_a_longer_frame():
    s = SimClockSession()
    inst = Instrument(s, max_rps=1000)
    inst.acquire()
    s.ro["frameTime"] = 1.5  # changed behind our back (a key we wrongly thought safe)
    s.calls.clear()
    inst.acquire()
    assert s.calls == [("wait", 0.55), ("wait", 1.0), ("image",)]


def guarded(session) -> Instrument:
    inst = Instrument(session, max_rps=1000)
    inst.budget_guard = True
    return inst


def test_calls_counted_per_kind():
    inst = Instrument(FakeSession(), max_rps=1000)
    inst.acquire()
    inst.set(focus=0.01)
    inst.set(wd=5e-3)  # touch guard reads the readouts first
    assert inst.ledger.calls == {"acquire": 1, "set": 2, "readouts": 1}
    assert sum(inst.ledger.calls.values()) == inst.ledger.requests


def test_action_guard_keeps_the_last_actions_for_submit():
    inst = guarded(FakeSession())
    cap = config.ACTION_BUDGET - config.ACTION_RESERVE
    for _ in range(cap):
        inst.set(focus=0.01)
    assert inst.writes_left() == 0
    with pytest.raises(RunBudgetSpent):
        inst.set(focus=0.01)
    inst.acquire()  # reads are still allowed
    assert inst.submit(value=1.0) == {"correct": True}  # the submit is never refused
    assert inst.ledger.writes == cap + 1


def test_scored_run_budget_comes_from_the_challenge_entry():
    s = FakeSession()
    s.challenge = {"id": "um-x", "budget": {"time": 600.0, "dose": None, "actions": 20, "attempts": 1}}
    inst = Instrument(s, max_rps=1000)
    assert inst.budget_guard  # a scored run guards itself
    assert inst.action_budget() == 20 and inst.writes_left() == 20 - config.ACTION_RESERVE
    s.challenge = "um-x"  # Client.sessions() gives only the id
    assert inst.action_budget() == config.ACTION_BUDGET


def test_guard_off_for_sandbox_scripts():
    inst = Instrument(FakeSession(), max_rps=1000)  # sandbox session: no challenge entry
    assert not inst.budget_guard
    inst.ledger.run = {"time_used": config.HARD_STOP_S + 100}
    inst.ledger.writes = config.ACTION_BUDGET
    inst.set(focus=0.01)
    inst.acquire()


class RefusingSession(FakeSession):
    def set(self, **values):
        raise FakeTwinError(422, "refused", "instrument_refused")


def test_refused_writes_count_against_the_budget():
    inst = guarded(RefusingSession())
    with pytest.raises(FakeTwinError):
        inst.set(focus=0.01)
    assert inst.ledger.writes == 0 and inst.ledger.maybe_writes == 1
    assert inst.writes_left() == config.ACTION_BUDGET - config.ACTION_RESERVE - 1


def test_stop_time_refuses_everything_but_submit():
    inst = guarded(FakeSession())
    inst.ledger.run = {"time_used": config.HARD_STOP_S}
    for call in (inst.acquire, inst.readouts, lambda: inst.set(focus=0.01)):
        with pytest.raises(RunBudgetSpent):
            call()
    assert inst.ledger.requests == 0
    inst.submit(value=1.0)
    assert inst.ledger.writes == 1


def test_rate_limiter_sleeps_only_after_a_burst(monkeypatch):
    from microscopy.instrument import client as client_mod

    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", slept.append)
    inst = Instrument(FakeSession(), max_rps=15.0)
    for _ in range(config.RATE_BURST):
        inst.readouts()
    assert slept == []  # the old fixed gap slept ~67 ms before each of these
    inst.readouts()
    assert len(slept) == 1 and 0 < slept[0] <= 1 / 15 + 1e-6
    assert inst.ledger.limiter_s == pytest.approx(slept[0])


def test_ledger_splits_time_inside_and_between_requests():
    import time as _time

    class Slow(FakeSession):
        def readouts(self):
            _time.sleep(0.05)
            return dict(self.ro)

    inst = Instrument(Slow(), max_rps=1000)
    inst.readouts()
    _time.sleep(0.03)  # our own work between requests
    led = inst.ledger
    assert led.calls_s["readouts"] == pytest.approx(led.call_s) and led.call_s >= 0.05
    assert led.client_s >= 0.03 and led.client_s + led.call_s == pytest.approx(led.elapsed_s, abs=0.01)
    snap = led.snapshot()
    assert {"call_s", "client_s", "limiter_s", "calls_s", "time_used", "wall_used"} <= set(snap)


def test_scored_run_clock_from_the_wait_reply_reaches_the_snapshot():
    s = SimClockSession()
    run = {"time_used": 12.5, "wall_used": 30.0}
    s.wait = lambda seconds: {"ok": True, "readouts": dict(s.ro), "run": run}
    inst = Instrument(s, max_rps=1000)
    inst.acquire()
    snap = inst.ledger.snapshot()
    assert inst.ledger.run_s == 12.5 and snap["time_used"] == 12.5 and snap["wall_used"] == 30.0
