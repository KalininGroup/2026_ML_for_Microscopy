"""Budget tracker and source alignment against a minimal in-memory instrument (no network, no browser)."""
import math

import numpy as np
import pytest

from semhunt.instrument import BudgetError, Limits, StageBudgetError, Tracked
from semhunt.stages import beam
from semhunt.trace import Trace


class FakeGun:
    """Only what these tests need: controls, a wait clock and the public transmission model."""

    def __init__(self, aligned=(-0.21, 0.13, 0.08, -0.19), start=(0.0, 0.0, 0.0, 0.0), kt=0.06, ks=0.10):
        self.c = dict(zip(beam.AXES, start), tilt=0.4, dwell=1e-6, res="1024x768", reduced=False, rsize=25)
        self.aligned, self.k, self.t, self.writes = np.array(aligned), np.array([kt, kt, ks, ks]), 0.0, 0

    def _T(self):
        p = np.array([self.c[k] for k in beam.AXES])
        return float(math.exp(-(((p - self.aligned) ** 2) / self.k).sum()))

    def schema(self): return {"controls": [], "actions": []}
    def get(self): return dict(self.c)
    def set(self, **v):
        self.writes += 1
        v = {k: (max(-1.0, min(1.0, x)) if k in beam.AXES else x) for k, x in v.items()}
        self.c.update(v)
        return {"ok": True, "applied": v, "errors": {}}
    def act(self, name): self.writes += 1; return {"ok": True}
    def readouts(self): return {"gunTransmission": self._T(), "frameTime": 1.3, "t": self.t}
    def state(self): return {"readouts": self.readouts(), "controls": self.get()}
    def wait(self, s): self.t += s; return {"ok": True, "t": self.t, **self.state()}
    def image(self): return np.zeros((768, 1024), np.uint16)
    def submit(self, **a): self.writes += 1; return {"correct": True, "reason": "correct", "score": 0.0, "status": "solved"}


def tracked(inst, **lim):
    return Tracked(inst, Limits(**lim), Trace(None), timing="simulated")


def test_source_alignment_takes_five_writes_and_carries_other_controls():
    g = FakeGun()
    t = tracked(g)
    t.state()
    assert g._T() < 0.5
    with t.stage("beam", max_actions=12):
        out = beam.align_source(t, first_extra={"tilt": 0.0, "rot": 0.0, "srot": 0.0, "bsX": 0.0, "bsY": 0.0})
    assert out["writes"] == 5 == g.writes and out["method"] == "model"
    assert out["T_end"] > 0.999 and g.c["tilt"] == 0.0


def test_source_alignment_falls_back_when_the_model_is_wrong():
    g = FakeGun(kt=0.11, ks=0.045)            # a server whose curvatures differ from the public model
    t = tracked(g)
    t.state()
    with t.stage("beam", max_actions=40):
        out = beam.align_source(t)
    assert out["method"] == "model+search" and out["T_end"] >= 0.97 and out["writes"] <= 40


def test_tracker_refuses_to_exceed_limits_and_keeps_one_action_for_the_answer():
    g = FakeGun()
    t = tracked(g, actions=5, attempts=1)
    for i in range(4):
        t.set(why="x", gtX=0.01 * i)
    with pytest.raises(BudgetError):
        t.set(why="one too many", gtX=0.5)
    assert g.writes == 4, "the refused write never reached the instrument"
    t.submit(x=0.0, y=0.0)
    assert g.writes == 5 and t.usage.actions == 5
    with pytest.raises(BudgetError):
        t.submit(x=0.0, y=0.0)               # one answer only


def test_stage_allowance_time_limit_and_logging():
    g = FakeGun()
    t = tracked(g, actions=150, time_s=10.0)
    with t.stage("small", max_actions=2):
        t.set(gtX=0.1); t.set(gtX=0.2)
        with pytest.raises(StageBudgetError):
            t.set(gtX=0.3)
    with pytest.raises(BudgetError):
        t.wait(9.5)                           # would pass 92 % of the 10 s limit
    t.frame("f")
    calls = [e for e in t.trace.events if e["type"] == "call"]
    assert [c["cost"] for c in calls if c["kind"] == "set"] == [1, 1]
    assert all("latency_s" in c and "actions_used" in c for c in calls)
    assert t.summary()["by_stage"]["small"]["actions"] == 2


def test_trace_drops_credential_like_fields():
    from semhunt.trace import scrub
    assert scrub({"X-API-Key": "s", "team_code": "c", "mag": 100, "nested": {"token": "t", "ok": 1}}) == {"mag": 100, "nested": {"ok": 1}}
