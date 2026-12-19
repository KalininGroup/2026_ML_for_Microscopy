"""A busy server must never end a run: Instrument resends retryable errors until its deadline."""

import httpx
import numpy as np
import pytest

from microscopy import config
from microscopy.instrument import client as client_mod
from microscopy.instrument.client import Instrument, retry_pause
from microscopy.instrument.fake import FakeTwinError

BUSY = FakeTwinError(503, "server busy, try again shortly", "busy", 5.0)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", slept.append)
    return slept


class FlakySession:
    """Raises each error in `errors` once, in order, then answers normally."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0
        self.ro = {"wdMin": 1e-3, "touchAlarm": False, "probeCurrent": 1e-10, "frameTime": 0.5}

    def _maybe_fail(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)

    def readouts(self):
        self._maybe_fail()
        return dict(self.ro)

    def acquire(self):
        self._maybe_fail()
        return np.zeros((768, 1024), np.uint16), dict(self.ro)

    def set(self, **values):
        self._maybe_fail()
        return {"ok": True}

    def act(self, name):
        self._maybe_fail()
        return {"ok": True}

    def submit(self, **answer):
        self._maybe_fail()
        return {"correct": True}


def test_busy_is_retried_past_the_old_five_attempt_limit(no_sleep):
    s = FlakySession(*[BUSY] * 12)
    inst = Instrument(s, max_rps=1e9)
    img, _ = inst.acquire()
    assert img.shape == (768, 1024)
    assert s.calls == 13
    assert inst.ledger.retries == 12
    assert 5.0 in no_sleep  # Retry-After honoured


def test_gives_up_after_deadline_so_finalize_can_run():
    inst = Instrument(FlakySession(*[BUSY] * 3), max_rps=1e9)
    inst.retry_until_s = 0.0  # already past the deadline
    with pytest.raises(FakeTwinError):
        inst.set(focus=1e-3)
    assert inst.ledger.events[-1]["kind"] == "error"
    assert inst.ledger.events[-1]["gave_up"] is True


def test_submit_keeps_retrying_after_the_stage_deadline():
    s = FlakySession(*[BUSY] * 4)
    inst = Instrument(s, max_rps=1e9)
    inst.retry_until_s = 0.0
    assert inst.submit(value=1.0) == {"correct": True}
    assert s.calls == 5


def test_session_limit_and_client_errors_are_not_retried():
    for err in (FakeTwinError(429, "limit", "session_limit"), FakeTwinError(422, "bad", "invalid")):
        s = FlakySession(err)
        with pytest.raises(FakeTwinError):
            Instrument(s, max_rps=1e9).readouts()
        assert s.calls == 1


def test_network_errors():
    req = httpx.Request("GET", "http://x")
    # a read timeout may have reached the server: fine to resend set, not act
    assert retry_pause("set", httpx.ReadTimeout("t", request=req)) == config.TRANSPORT_RETRY_PAUSE_S
    assert retry_pause("act", httpx.ReadTimeout("t", request=req)) is None
    # a refused connection never reached it: resend anything
    assert retry_pause("act", httpx.ConnectError("refused", request=req)) == config.TRANSPORT_RETRY_PAUSE_S
    assert retry_pause("submit", FakeTwinError(502, "bad gateway")) == config.TRANSPORT_RETRY_PAUSE_S
    assert retry_pause("act", FakeTwinError(504, "gateway timeout")) is None


def test_connect_retries_busy_session_creation(monkeypatch):
    import semtwin

    attempts = []

    class FakeClient:
        def session(self, **kw):
            attempts.append(kw)
            if len(attempts) < 3:
                raise semtwin.TwinError(503, "server busy, try again shortly", "busy", 5.0)
            return FlakySession()

    monkeypatch.setattr(client_mod, "client", FakeClient)
    inst = client_mod.connect(specimen="asic", seed=1)
    assert isinstance(inst, Instrument)
    assert len(attempts) == 3
