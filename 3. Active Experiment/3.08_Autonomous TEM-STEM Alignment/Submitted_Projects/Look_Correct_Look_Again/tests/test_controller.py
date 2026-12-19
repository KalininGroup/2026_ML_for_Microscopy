"""Smoke tests for the closed loop with a stand-in microscope and stand-in estimators."""

import numpy as np
import pytest

from tem_align import controller
from tem_align.aberrations import Aberrations, phase_error, to_vector
from tests.fakes import FakeMicroscope

pytestmark = pytest.mark.smoke
LAMBDA_PM = 2.5079


class SealedFake(FakeMicroscope):
    """Adds what the restricted microscope has: a Cs knob reading and no true Cs in state()."""

    def aberrations(self, **kw):
        super().aberrations(**kw)
        return {"Cs_knob_um": self.cs}

    def state(self):
        s = super().state()
        s.pop("Cs_um")
        return s

    def true_state(self) -> np.ndarray:
        vec = [c for k in ("A1", "B2", "A2", "A3") for c in to_vector(*self.ab[k], {"A1": 2, "B2": 1, "A2": 3, "A3": 4}[k])]
        return np.array([self.defocus, self.cs, *vec]) + self.hidden.as_array()


def true_error(m: SealedFake) -> float:
    return phase_error(Aberrations.from_array(m.true_state()), LAMBDA_PM)


def test_perfect_estimator_converges_in_two_rounds():
    m = SealedFake()
    trace = controller.tune(m, lambda stack: m.true_state())
    assert trace.stopped == "converged" and trace.acquisitions == 10
    assert true_error(m) < 0.3  # only the 0.1 nm defocus rounding is left


def test_noisy_estimator_improves_and_stays_within_budget():
    m = SealedFake()
    rng = np.random.default_rng(0)
    start = true_error(m)
    trace = controller.tune(m, lambda stack: m.true_state() * (1 + 0.2 * rng.normal(size=10)))
    assert trace.acquisitions <= 150 and true_error(m) < 0.01 * start


def test_best_setting_is_restored_when_a_late_estimate_is_wild():
    m = SealedFake()
    calls = {"n": 0}

    def estimator(stack):
        calls["n"] += 1
        truth = m.true_state()
        # round 3 sees the truth but answers with a correction that wrecks the state
        return truth if calls["n"] != 3 else truth + np.array([0, 0, 500.0, 0, 0, 0, 0, 0, 0, 0])

    cfg = controller.LoopConfig(max_rounds=3, stop_error=0.0)
    controller.tune(m, estimator, cfg)
    assert true_error(m) < 0.3  # the state judged best (round 2), not the wrecked one


def test_budget_smaller_than_one_round_acquires_nothing():
    m = SealedFake()
    trace = controller.tune(m, lambda stack: m.true_state(), controller.LoopConfig(budget=4))
    assert trace.acquisitions == 0 and trace.stopped == "budget"


def test_acquire_stack_restores_the_defocus():
    m = SealedFake()
    m.set(defocus_nm=12.3)
    stack = controller.acquire_stack(m, (0.0, -20.0, 20.0))
    assert stack.shape == (3, 8, 8) and m.defocus == 12.3
