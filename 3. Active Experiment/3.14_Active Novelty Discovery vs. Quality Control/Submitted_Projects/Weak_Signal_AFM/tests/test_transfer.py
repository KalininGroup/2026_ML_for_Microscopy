"""Exercise the guard through the actual sampler, including the budget boundary."""
import numpy as np
import pytest

from novelty import run_checked
from transfer import ReferenceGuard, TipReplay, cyclic_check, loop_span
from twin import ArrayTwin


def sample():
    r, c = np.mgrid[:19, :19]
    voltage = np.linspace(0, 1, 128)
    image = 1 + (r + c) / 50
    return ArrayTwin(image, image[..., None] * voltage, voltage)


def test_injected_gain_never_changes_the_scoring_map():
    stream = TipReplay(sample(), 2, .1, 5, jitter=0)
    before = stream.measure(2, 3)
    np.testing.assert_allclose(stream.measure(2, 3), before * .1)
    np.testing.assert_array_equal(stream.full_spectra_for_scoring()[2, 3], before)


@pytest.mark.parametrize("gain, budget, alarm", [(1., 14, None), (.1, 14, 20), (.1, 9, None)])
def test_reference_reads_cost_budget_and_failed_batch_stays_out_of_final_fit(gain, budget, alarm):
    guard = ReferenceGuard()
    stream = TipReplay(sample(), 11, gain, 0, jitter=0)
    run = run_checked(stream, lambda x: np.log10(x[-1]), "spread", budget=budget, guard=guard, z=np.inf)
    assert guard.alarm == alarm
    assert len(run.roles) == stream.n_measured == (alarm or 10 + budget)
    assert run.roles.count("reference") == (2 if alarm else int(budget >= 10))
    assert not run.used[np.array(run.roles) == "reference"].any()
    if alarm:
        assert run.decisions[10:18] == ["quarantine"] * 8
        assert run.used.sum() == 10
        seed_only = run_checked(sample(), lambda x: np.log10(x[-1]), "spread", budget=0)
        np.testing.assert_allclose(run.prediction, seed_only.prediction)


def test_one_bad_site_does_not_stop_scan():
    guard = ReferenceGuard(interval=2)
    reads = iter([-3., 0.])
    values, roles, used = [0., 0., -1., -1.], ["seed"]*2 + ["chosen"]*2, [True]*4
    assert not guard.poll(values, roles, used, 2, lambda k: next(reads))
    assert guard.alarm is None


@pytest.mark.parametrize("period, cycles", [(64, 3), (32, 8)])
def test_repeated_sweeps_and_single_spike(period, cycles):
    phase = np.linspace(0, np.pi*2, period, endpoint=False)
    shape = cyclic_check(np.tile(np.sin(phase), cycles))
    response = np.tile(np.sin(phase + .25), cycles) + np.arange(period*cycles)*1e-6
    assert shape(response) is None
    assert loop_span(response) == pytest.approx(loop_span(-response))
    response[10] += 20
    assert shape(response) == "spike"


def test_ramp_has_no_cycle():
    with pytest.raises(ValueError):
        cyclic_check(np.arange(192))
