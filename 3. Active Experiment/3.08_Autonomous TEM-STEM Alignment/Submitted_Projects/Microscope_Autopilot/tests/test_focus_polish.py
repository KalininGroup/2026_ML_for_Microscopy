"""The calibrated focus polish in submissions/tem_align.py, on a fake microscope (no simulator needed).

It must converge when the fit behaves as calibrated, and do no harm when it does not: a reversed sign
convention or a knob pinned at its limit must leave the microscope where the polish found it.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("tem_align", Path(__file__).resolve().parents[1] / "submissions" / "tem_align.py")
ta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ta)

TARGET = -65.8


class FakeTem:
    """true defocus = knob + hidden; the fit reads the calibrated curve (or its mirror image when sign=-1)."""

    def __init__(self, hidden, knob=0.0, sign=1.0, limit=150.0):
        self.hidden, self.knob, self.sign, self.limit = hidden, knob, sign, limit
        self.a1, self.ang, self.calls = 0.0, 0.0, 0

    def state(self):
        return {"defocus_nm": self.knob, "aberrations": {"A1": self.a1, "A1a": self.ang}}

    def set(self, defocus_nm):
        self.knob = max(-self.limit, min(self.limit, float(defocus_nm)))

    def aberrations(self, A1):
        self.a1, self.ang = float(A1[0]), float(A1[1])

    def analyze(self, name):
        self.calls += 1
        true = self.knob + self.hidden
        if self.sign > 0:
            fit = float(np.interp(true, ta._CAL_TRUE, ta._CAL_FIT)) if ta._CAL_TRUE[0] <= true <= ta._CAL_TRUE[-1] else true - 1.0
        else:
            fit = -true
        th = math.radians(2 * self.ang)
        fx, fy = ta._A_GAIN * self.a1 * math.cos(th) + ta._A_OFF[0], ta._A_GAIN * self.a1 * math.sin(th) + ta._A_OFF[1]
        return {"result": {"defocus_nm": round(fit, 1), "astigmatism_nm": math.hypot(fx, fy),
                           "astigmatism_deg": (math.degrees(math.atan2(fy, fx)) / 2.0) % 180.0, "score": 0.5}}

    @property
    def true(self):
        return self.knob + self.hidden


def test_polish_converges_on_the_calibrated_fit():
    tem = FakeTem(hidden=-30.0, knob=TARGET + 30.0 + 3.0)      # true defocus starts 3 nm from the target
    ta._polish(tem, TARGET)
    assert abs(tem.true - TARGET) <= 0.15
    assert tem.calls <= ta._POLISH_MAX


def test_polish_undoes_a_step_under_a_reversed_sign():
    tem = FakeTem(hidden=0.0, knob=70.0, sign=-1.0)             # true +70 nm reads as -70: inside the table
    ta._polish(tem, TARGET)
    assert tem.knob == 70.0                                      # the wrong-way step was undone
    assert tem.calls == 2


def test_polish_stops_when_the_knob_is_pinned():
    tem = FakeTem(hidden=-80.0, knob=10.0, limit=10.0)          # true -70 nm; the fix needs +4.2 nm, past the limit
    ta._polish(tem, TARGET)
    assert tem.knob == 10.0
    assert tem.calls == 1


def test_polish_is_skipped_outside_the_calibrated_range():
    tem = FakeTem(hidden=0.0, knob=-20.0)
    ta._polish(tem, -20.0)                                       # a target the calibration does not cover
    assert tem.calls == 0
