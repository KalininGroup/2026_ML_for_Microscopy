"""Budget, causality and action boundaries for the gradual-drift monitor."""
import numpy as np
import pytest

from novelty import run_checked
from transfer import DriftGuard, ReferenceGuard, TipReplay
from twin import ArrayTwin


def sample():
    r, c = np.mgrid[:22, :22]
    voltage = np.linspace(0, 1, 128)
    image = 1 + (r + c) / 100
    return ArrayTwin(image, image[..., None] * voltage, voltage)


def measure(last):
    return np.log10(last[-1])


def test_linear_ramp_starts_at_onset_and_holds_final_gain():
    twin = sample()
    base = twin.measure(7, 7)[-1]
    sensor = TipReplay(twin, onset=3, gain=.4, seed=21, jitter=0, ramp_calls=3)
    gains = [sensor.measure(7, 7)[-1] / base for _ in range(7)]
    np.testing.assert_allclose(gains, [1., 1., .8, .6, .4, .4, .4])
    assert sensor.full_spectra_for_scoring()[7, 7, -1] == base


@pytest.mark.parametrize("length", [0, -1, 1.5])
def test_invalid_ramp(length):
    with pytest.raises(ValueError):
        TipReplay(sample(), 1, .5, 0, ramp_calls=length)


@pytest.mark.parametrize("settings", [
    {"stop_ratio": .9}, {"warning_ratio": 1}, {"trigger": 0},
    {"watch_interval": 0}, {"watch_interval": 19}
])
def test_invalid_guard(settings):
    with pytest.raises(ValueError):
        DriftGuard(**settings)


@pytest.mark.parametrize("ramp_calls", [1, 20])
def test_moderate_loss_warns_without_discarding_the_batch(ramp_calls):
    guard = DriftGuard(trigger=100.)
    stream = TipReplay(sample(), 11, .7, 0, jitter=0, ramp_calls=ramp_calls)
    run = run_checked(stream, measure, "spread", guard=guard, z=np.inf)
    assert guard.warning is not None and 11 < guard.warning < 50
    assert guard.alarm is None and stream.n_measured == 50
    np.testing.assert_array_equal(run.used, np.array(run.roles) != "reference")
    assert any(reason == "watch" for _, reason, _ in guard.checks)


def test_stable_uses_fewer_probes_and_covers_more_sites():
    def scan(guard):
        return run_checked(sample(), measure, "spread", guard=guard, z=np.inf)
    fixed, adaptive = scan(ReferenceGuard()), scan(DriftGuard())
    assert len(fixed.roles) == len(adaptive.roles) == 50
    assert adaptive.roles.count("reference") < fixed.roles.count("reference")
    assert len(np.unique(adaptive.measured, axis=0)) > len(np.unique(fixed.measured, axis=0))


def test_abrupt_loss_stops_and_quarantines():
    guard = DriftGuard()
    stream = TipReplay(sample(), 11, .1, 4, jitter=0)
    run = run_checked(stream, measure, "spread", guard=guard, z=np.inf)
    assert guard.warning == guard.alarm == len(run.roles) < 28
    assert guard.checks[0][1] == "residual"
    assert run.roles[-2:] == ["reference", "reference"]
    assert not run.used[10:].any()


@pytest.mark.parametrize("guard", [ReferenceGuard(interval=8), DriftGuard(interval=8, watch_interval=8)])
def test_last_two_probes_clear_suspicion_without_overrunning(guard):
    class OneBadReading(ArrayTwin):
        def measure(self, row, col):
            reading = super().measure(row, col)
            return reading * .1 if self.n_measured == 19 else reading

    t = sample()
    stream = OneBadReading(t.overview(), t.full_spectra_for_scoring(), t.energy)
    run = run_checked(stream, measure, "spread", guard=guard, z=np.inf, budget=10)
    assert run.roles[-2:] == ["reference", "reference"]
    assert guard.alarm is None and getattr(guard, "warning", None) is None
    assert stream.n_measured == len(run.roles) == 20


def test_score_can_only_request_a_check_and_excludes_rejected_seeds():
    guard = DriftGuard()
    values = [4., 0., .1, .2, .2, .2]
    roles = ["seed"] * 3 + ["chosen"] * 3
    used = [False] + [True] * 5
    for _ in range(4):
        guard.observe(-.15, 0., .1)
    reads = []
    def read(i):
        reads.append(i)
        values.append(values[i])
        return values[-1]
    assert not guard.poll(values, roles, used, 1, read)
    assert not reads
    assert not guard.poll(values, roles, used, 2, read)
    assert reads == [2] and guard.warning is None and guard.score == 0.
    assert guard.checks == [(7, "residual", 0.)]


def test_no_pair_means_no_reference_decision():
    guard = DriftGuard()
    guard.observe(-1., 0., .2)
    assert not guard.poll([0.] * 20, ["seed"] + ["chosen"]*19, [True]*20, 10,
                          lambda _: pytest.fail("need two reference sites"))
    assert not guard.checks
