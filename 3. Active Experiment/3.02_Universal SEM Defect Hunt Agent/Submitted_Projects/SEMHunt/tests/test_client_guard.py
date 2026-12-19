"""The client refuses scoring tasks, undocumented routes and a missing key. No network is used."""
import json

import httpx
import pytest

from semhunt import client as cl


def make(allow_scoring=False):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        p = request.url.path
        if p.endswith("/start") or p.endswith("/restart"):
            cid = p.split("/")[3]
            return httpx.Response(201, json={"id": "sess-" + cid, "challenge": {"id": cid, "clock": {"mode": "simulated", "scale": 1.0}}})
        if p.endswith("/controls") and request.method == "POST":
            return httpx.Response(200, json={"ok": True, "applied": json.loads(request.content)["values"], "errors": {}})
        return httpx.Response(200, json={"ok": True})

    c = cl.GuardedClient("https://example.invalid", "k" * 43, allow_scoring=allow_scoring,
                         transport=httpx.MockTransport(handler), min_interval_s=0.0)
    return c, seen


def test_missing_key_is_a_clear_error():
    with pytest.raises(cl.MissingKeyError) as e:
        cl.load_key({})
    assert cl.KEY_ENV in str(e.value) and "--dry-run" in str(e.value)
    assert cl.load_key({cl.KEY_ENV: " abc "}) == "abc"


@pytest.mark.parametrize("cid", ["hunt-particle-find", "hunt-gap-particle", "find-particle", "align-column"])
def test_scoring_ids_cannot_be_started_or_restarted(cid):
    c, seen = make()
    with pytest.raises(cl.ScoringGuardError):
        c.start(cid)
    with pytest.raises(cl.ScoringGuardError):
        c.restart(cid)
    assert seen == [], "nothing may reach the network"


def test_practice_ids_pass_and_their_sessions_are_writable():
    c, seen = make()
    s = c.start("try-hunt-particle-find")
    assert s.set(mag=150)["applied"] == {"mag": 150}
    c.restart("try-hunt-particle-find")
    assert ("POST", "/v1/challenges/try-hunt-particle-find/start") in seen
    assert ("POST", "/v1/challenges/try-hunt-particle-find/restart") in seen


def test_unknown_sessions_cannot_be_written_without_the_flags():
    c, seen = make()
    from semhunt._vendor.semtwin import Session
    foreign = Session(c, "someone-elses-or-a-scoring-session", {"mode": "simulated", "scale": 1.0})
    for call in (lambda: foreign.set(mag=100), lambda: foreign.submit(x=0.0, y=0.0), lambda: foreign.give_up(),
                 lambda: foreign.wait(1.0), lambda: foreign.act("photo")):
        with pytest.raises(cl.ScoringGuardError):
            call()
    assert seen == []
    foreign.readouts()                      # reads are harmless and allowed
    assert seen == [("GET", "/v1/sessions/someone-elses-or-a-scoring-session/readouts")]


def test_scoring_needs_the_explicit_switch():
    c, seen = make(allow_scoring=True)
    c.start("hunt-particle-find")
    assert seen == [("POST", "/v1/challenges/hunt-particle-find/start")]


@pytest.mark.parametrize("path", ["/admin", "/v1/admin/runs", "/designer", "/v1/samples", "/v1/register", "/samples/x",
                                   "/v1/sessions/abc/../../admin", "/v1/challenges/try-x/unknown"])
def test_undocumented_routes_are_refused(path):
    c, seen = make(allow_scoring=True)
    with pytest.raises(cl.ForbiddenRouteError):
        c.request("GET", path)
    assert seen == []


def test_sandbox_and_key_never_leak():
    c, _ = make()
    with pytest.raises(cl.ForbiddenRouteError):
        c.session("mems", 7)
    assert "k" * 10 not in repr(c)


def _flaky(drop_paths, state):
    """A transport that drops the first request to each path in ``drop_paths`` (after acting on a submit)."""
    dropped = set()

    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        state["seen"].append((request.method, p))
        if p.endswith("/start"):
            return httpx.Response(201, json={"id": "s1", "challenge": {"id": "try-hunt-x", "attempts_left": 3,
                                                                       "clock": {"mode": "simulated", "scale": 1.0}}})
        if p.endswith("/submit"):
            state["submits"] += 1
            if state["arrives"]:
                state["left"], state["status"] = 2, "solved"
        if p == "/v1/challenges/try-hunt-x":
            return httpx.Response(200, json={"id": "try-hunt-x", "attempts_left": state["left"], "status": state["status"], "score": 0})
        if any(p.endswith(d) for d in drop_paths) and p not in dropped:
            dropped.add(p)
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if p.endswith("/submit"):
            return httpx.Response(200, json={"correct": True, "reason": "correct", "score": 0, "attempts_left": 2, "status": "solved"})
        return httpx.Response(200, json={"ok": True, "readouts": {}})

    return handler


def test_a_dropped_wait_is_repeated(monkeypatch):
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    st = {"seen": [], "submits": 0, "arrives": False, "left": 3, "status": "open"}
    c = cl.GuardedClient("https://example.invalid", "k" * 43, transport=httpx.MockTransport(_flaky(["/wait"], st)), min_interval_s=0.0)
    s = c.start("try-hunt-x")
    assert c.request("POST", s.base + "/wait", json={"seconds": 0.1}).json()["ok"]
    assert c.transport_drops == 1


@pytest.mark.parametrize("arrives", [True, False])
def test_a_dropped_submit_is_not_sent_twice_when_it_arrived(monkeypatch, arrives):
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    st = {"seen": [], "submits": 0, "arrives": arrives, "left": 3, "status": "open"}
    c = cl.GuardedClient("https://example.invalid", "k" * 43, transport=httpx.MockTransport(_flaky(["/submit"], st)), min_interval_s=0.0)
    s = c.start("try-hunt-x")
    v = s.submit(x=1e-6, y=2e-6)
    if arrives:                       # the answer was counted although the reply was lost: one submit only
        assert st["submits"] == 1 and v["correct"] and v.get("recovered")
    else:                             # in this double the first submit is treated as never processed: it is sent again
        st2 = st["submits"]
        assert st2 == 2 and v["correct"]


def test_a_dropped_start_is_not_repeated(monkeypatch):
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)

    def handler(request):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    c = cl.GuardedClient("https://example.invalid", "k" * 43, transport=httpx.MockTransport(handler), min_interval_s=0.0)
    with pytest.raises(httpx.TransportError):
        c.start("try-hunt-x")
    assert c.n_requests == 1


def test_lost_start_reply_is_recovered_from_the_session_list(monkeypatch):
    """A start whose reply is lost is not sent again: the session the server made is adopted."""
    import httpx
    from semhunt import client as cl

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/start"):
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if request.url.path == "/v1/sessions":
            n = sum(1 for c in calls if c[1] == "/v1/sessions")
            return httpx.Response(200, json={"sessions": [] if n < 2 else [{"id": "abc", "challenge": "try-hunt-particle-size", "clock": "wall"}]})
        if request.url.path == "/v1/challenges/try-hunt-particle-size":
            return httpx.Response(200, json={"id": "try-hunt-particle-size", "status": "open", "attempts_left": 3, "clock": "wall"})
        return httpx.Response(404, json={"detail": "?"})

    c = cl.GuardedClient("https://example.invalid", "k", min_interval_s=0.0)
    c.http = httpx.Client(base_url="https://example.invalid", transport=httpx.MockTransport(handler))
    s = c.open_run("try-hunt-particle-size", poll_s=0.01)
    assert s.id == "abc"
    assert sum(1 for c_ in calls if c_[1].endswith("/start")) == 1
    assert c.session_challenge["abc"] == "try-hunt-particle-size"


def test_adopt_refuses_scoring_task_without_flag():
    import pytest
    from semhunt import client as cl
    c = cl.GuardedClient("https://example.invalid", "k", min_interval_s=0.0)
    with pytest.raises(cl.ScoringGuardError):
        c.adopt("hunt-particle-size")
