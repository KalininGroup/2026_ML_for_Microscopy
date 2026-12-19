"""Outages: every stage must survive a server that drops out, and must not hide real errors."""

import httpx
import pytest

from microscopy import align, challenges, config, locate
from microscopy.instrument.fake import FakeInstrument, FakeTwinError
from microscopy.outage import is_outage, keep_trying

CID = "um-asic-pad"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(config, "OUTAGE_PAUSE_S", 0.001)


def busy():
    return FakeTwinError(503, "server busy", "busy", retry_after=0.001)


def test_what_counts_as_an_outage():
    assert is_outage(busy()) and is_outage(httpx.ReadTimeout("no reply")) and is_outage(TimeoutError())
    assert not is_outage(FakeTwinError(409, "run over", "run_over"))
    assert not is_outage(FakeTwinError(429, "too many sessions", "session_limit"))
    assert not is_outage(ValueError())


def test_real_errors_are_raised_at_once():
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("bug")

    with pytest.raises(ValueError):
        keep_trying(broken, "test")
    assert len(calls) == 1


class Flaky:
    """Every 7th call to the server fails: in turn one lost reply, or a busy spell longer than the client retries."""

    def __init__(self, inst):
        self.calls, self.failures, self.busy_left = 0, 0, 0
        for name in ("set", "acquire", "readouts", "wait", "state"):
            self.wrap(inst.s, name)

    def wrap(self, session, name):
        real = getattr(session, name)

        def call(*args, **kwargs):
            if self.busy_left:
                self.busy_left -= 1
                raise busy()
            self.calls += 1
            if self.calls % 7 == 0:
                self.failures += 1
                if self.failures % 2:
                    raise httpx.ReadTimeout("no reply")
                self.busy_left = 5
                raise busy()
            return real(*args, **kwargs)

        setattr(session, name, call)


def test_align_and_locate_give_the_same_result_on_a_flaky_server():
    steady, shaky = (FakeInstrument.for_challenge(CID, seed=2) for _ in range(2))
    flaky = Flaky(shaky)
    results = []
    for inst in (steady, shaky):
        align.solve(inst, challenges.briefing(CID))
        results.append(locate.solve(inst, challenges.briefing(CID)))
    assert flaky.failures >= 5
    assert shaky.s.transmission() > 0.95
    assert results[1].debug["recognised"]
    for axis in ("x", "y"):
        assert results[1].answer[axis] == pytest.approx(results[0].answer[axis], abs=2e-6)
    # locate sets the bond pad's focus from the stage wd without images (config.LOCATE_FOCUS): compare with steady
    assert shaky.controls()["focus"] == pytest.approx(steady.controls()["focus"], abs=1e-4)
