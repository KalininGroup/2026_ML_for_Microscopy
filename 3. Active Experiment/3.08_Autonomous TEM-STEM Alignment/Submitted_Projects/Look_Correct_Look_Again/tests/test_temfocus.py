"""Smoke tests for the TEM focus routine with a stand-in microscope."""

import numpy as np
import pytest

from tem_align import temfocus

pytestmark = pytest.mark.smoke


class FakeTem:
    """true defocus = knob + offset; the fit has the table's errors and may flip the sign."""

    def __init__(self, offset=37.0, a1=(30.0, 25.0), bias=None, flip=False, score=0.6):
        self.offset, self.bias, self.flip, self.score = offset, bias, flip, score
        self.knob, self.stig = 0.0, 0j
        self.hidden_a1 = a1[0] * np.exp(2j * np.deg2rad(a1[1]))
        self.analyses = 0

    def set(self, defocus_nm):
        self.knob = round(defocus_nm, 1)

    def state(self):
        return {"defocus_nm": self.knob,
                "aberrations": {"A1": abs(self.stig), "A1a": float(np.degrees(np.angle(self.stig)) / 2 % 180)}}

    def aberrations(self, A1):
        self.stig = A1[0] * np.exp(2j * np.deg2rad(A1[1]))

    def analyze(self, name):
        self.analyses += 1
        true = self.knob + self.offset
        a = self.stig + self.hidden_a1
        bias, false_astig = temfocus.fit_errors(true) if self.bias is None else (self.bias, 0j)
        fit, a = true + bias, a + false_astig
        return {"result": {"defocus_nm": abs(fit) if self.flip else fit, "astigmatism_nm": abs(a),
                           "astigmatism_deg": float(np.degrees(np.angle(a)) / 2 % 180), "score": self.score}}

    @property
    def true_defocus(self):
        return self.knob + self.offset

    @property
    def true_astigmatism(self):
        return abs(self.stig + self.hidden_a1)


@pytest.mark.parametrize("flip", [False, True])
def test_reaches_target_and_removes_astigmatism(flip):
    tem = FakeTem(flip=flip)
    log = temfocus.focus_and_stigmate(tem, target_df_nm=-61.3)
    assert tem.true_defocus == pytest.approx(-61.3, abs=0.11)  # knob resolution 0.1 nm
    assert tem.true_astigmatism < 0.3 and log["analyses"] == tem.analyses <= 60


def test_untrustworthy_fits_leave_the_microscope_as_found():
    tem = FakeTem(score=0.1)
    log = temfocus.focus_and_stigmate(tem, target_df_nm=-61.3)
    assert "failed" in log and tem.knob == 0.0 and tem.true_astigmatism == pytest.approx(30.0)


def test_estimate_offset_picks_the_branch_that_follows_the_knob():
    knobs = np.array([-140.0, -120.0, -100.0])
    offset, spread = temfocus.estimate_offset(knobs, np.abs(knobs + 37.0))  # magnitudes only
    assert offset == pytest.approx(37.0) and spread == pytest.approx(0.0)


def test_fit_errors_are_inverted():
    for true in (-90.0, -61.3, -40.2):
        bias, _ = temfocus.fit_errors(true)
        assert temfocus.true_defocus(true + bias) == pytest.approx(true, abs=0.05)
