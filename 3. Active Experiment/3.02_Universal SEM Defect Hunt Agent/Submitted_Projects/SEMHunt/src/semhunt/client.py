"""Thin, typed wrapper over the organizers' starter client (vendored in ``semhunt._vendor.semtwin``).

Safety properties, all enforced below the level that stages and the runner work at:

* The API key is read from the environment variable ``SEMTWIN_API_KEY`` only. It is never
  written to disk, never logged and never part of an exception message.
* Only documented ``/v1`` routes are sent. Anything else is refused before it leaves the machine.
* A challenge id that does not start with ``try-`` (a scoring task: one attempt, no restart)
  cannot be started or restarted, and a session of such a run cannot be written to, unless the
  client was created with ``allow_scoring=True``. The runner sets that only when both
  ``--scoring`` and ``--i-understand-one-attempt`` are given.
* 429 and 503 are retried after the server's ``Retry-After``; a small pause between calls keeps
  the request rate far below the limit (20 requests/s).
"""
from __future__ import annotations

import os
import re
import time
from typing import Any

import numpy as np

from ._vendor.semtwin import Client as _Client
from ._vendor.semtwin import Session as _Session
from ._vendor.semtwin import TwinError

KEY_ENV = "SEMTWIN_API_KEY"
URL_ENV = "SEMTWIN_URL"
DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
PRACTICE_PREFIX = "try-"
VENDORED_COMMIT = "312fc7edfb21b2cc2cda5d28559620b34bf6c2ba"

# documented routes (API reference); the session routes are matched after the session id
_ALLOWED = re.compile(
    r"^/v1/(info|status|me|challenges|scores/me|leaderboard|plays|sessions"
    r"|challenges/[A-Za-z0-9_-]{1,64}(/(start|restart|feedback))?"
    r"|sessions/[A-Za-z0-9_-]{1,128}(/(schema|controls|actions|wait|readouts|state|image|submit|give-up|ping))?)$")
_CHALLENGE_WRITE = re.compile(r"^/v1/challenges/([A-Za-z0-9_-]{1,64})/(start|restart)$")
_SESSION_WRITE = re.compile(r"^/v1/sessions/([A-Za-z0-9_-]{1,128})/(controls|actions|wait|submit|give-up)$")


class MissingKeyError(RuntimeError):
    pass


class ScoringGuardError(RuntimeError):
    """A call would have touched a scoring task without the explicit scoring flags."""


class ForbiddenRouteError(RuntimeError):
    """A call to a route outside the documented participant API was refused locally."""


def load_key(env: dict | None = None) -> str:
    """The API key from ``SEMTWIN_API_KEY``; a clear error when it is absent."""
    key = (env if env is not None else os.environ).get(KEY_ENV, "").strip()
    if not key:
        raise MissingKeyError(
            f"{KEY_ENV} is not set. Export the operator key in this shell (for example\n"
            f'    export {KEY_ENV}="$(cat ~/.semtwin_keys/claude-1.key)"\n'
            f"), or use --dry-run to work against the offline stub. semhunt never stores the key.")
    return key


def is_practice_id(challenge_id: str) -> bool:
    return isinstance(challenge_id, str) and challenge_id.startswith(PRACTICE_PREFIX)


class GuardedClient(_Client):
    """The starter client plus the route allow-list, the scoring guard, retries and gentle pacing."""

    def __init__(self, url: str, key: str, timeout: float = 120.0, allow_scoring: bool = False,
                 min_interval_s: float = 0.02, transport: Any = None):
        super().__init__(url, key, timeout=timeout)
        import httpx
        self.http.close()
        if transport is not None:               # tests: no network
            self.http = httpx.Client(base_url=self.url, headers={"X-API-Key": key}, timeout=timeout, transport=transport)
        else:
            # A direct connection, whatever HTTPS_PROXY says (set SEMHUNT_USE_PROXY=1 to go through it). On the
            # development machine that variable points at a local proxy for other traffic; under load it held each
            # call for 5 to 20 s, cut starts off after 30 s and answered 502, and the server's clock counts all of
            # that (Dec 15: runs of 4 s counted 40 to 70 s). Direct, a call takes 0.2 to 0.4 s.
            direct = os.environ.get("SEMHUNT_USE_PROXY", "") != "1"
            self.http = httpx.Client(base_url=self.url, headers={"X-API-Key": key}, timeout=timeout, trust_env=not direct,
                                     limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120.0))
        self.allow_scoring = bool(allow_scoring)
        self.min_interval_s = min_interval_s
        self._last = 0.0
        self.session_challenge: dict[str, str] = {}     # session id -> challenge id, as learned from replies
        self.sandbox_ids: set[str] = set()              # sandbox sessions opened with ``sandbox()``
        self.attempts_left: dict[str, Any] = {}         # session id -> attempts left when the run was opened / last answered
        self.n_requests = 0
        self.retries = 0
        self.transport_drops = 0

    def __repr__(self) -> str:                  # never show the key
        return f"GuardedClient(url={self.url!r}, allow_scoring={self.allow_scoring})"

    def _guard(self, method: str, path: str) -> None:
        bare = path.split("?", 1)[0]
        if not _ALLOWED.match(bare):
            raise ForbiddenRouteError(f"refused {method} {bare}: not a documented participant route")
        sid = bare.split("/")[3] if bare.startswith("/v1/sessions/") else None
        if sid is not None and sid in self.sandbox_ids:
            return                               # a sandbox session that this client opened: no score, any call
        if method.upper() == "DELETE":
            raise ScoringGuardError(f"refused DELETE {bare}: a challenge session ends by submitting or giving up")
        if self.allow_scoring:
            return
        m = _CHALLENGE_WRITE.match(bare)
        if m and not is_practice_id(m.group(1)):
            raise ScoringGuardError(
                f"refused {m.group(2)} of '{m.group(1)}': it is a scoring task (one attempt, no restart). "
                f"Practice ids start with '{PRACTICE_PREFIX}'. A scoring run needs both --scoring and "
                f"--i-understand-one-attempt.")
        m = _SESSION_WRITE.match(bare)
        if m:
            ch = self.session_challenge.get(m.group(1))
            if ch is None or not is_practice_id(ch):
                raise ScoringGuardError(
                    f"refused {m.group(2)} on session of '{ch or 'an unknown run'}': only sessions that this client "
                    f"opened for a practice task can be written to without the scoring flags.")

    def request(self, method: str, path: str, **kw: Any):
        """One guarded request. Retries: 503 / 429 as the server asks; a dropped connection up to three times for
        calls inside a session that are safe to repeat (reads, absolute control writes, waits). A dropped ``submit``
        is not repeated blindly: the task's state tells whether the answer arrived (see ``_submit_outcome``).
        ``start`` and ``restart`` are never repeated here."""
        import httpx
        self._guard(method, path)
        bare = path.split("?", 1)[0]
        m = _SESSION_WRITE.match(bare)
        in_session = bare.startswith("/v1/sessions/")
        is_submit = bool(m and m.group(2) == "submit")
        drops = 0
        for attempt in range(8):
            gap = self.min_interval_s - (time.monotonic() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.monotonic()
            self.n_requests += 1
            try:
                return super().request(method, path, **kw)
            except TwinError as e:
                retryable = e.status == 503 or (e.status == 429 and e.retry_after)
                if not retryable or attempt == 7:
                    raise
                self.retries += 1
                time.sleep(min(e.retry_after or 2.0, 60.0))
            except httpx.TransportError:
                drops += 1
                if not in_session or drops > 3:
                    raise
                self.retries += 1
                self.transport_drops += 1
                time.sleep(0.3 * drops)
                if is_submit:
                    done = self._submit_outcome(m.group(1))
                    if done is not None:
                        return done
        raise AssertionError("unreachable")

    def _submit_outcome(self, session_id: str):
        """After a dropped ``submit``: a stand-in reply if the task shows that the answer was counted, else None."""
        import httpx
        ch_id = self.session_challenge.get(session_id)
        before = self.attempts_left.get(session_id)
        if ch_id is None or before is None:
            return None
        try:
            ch = super().request("GET", f"/v1/challenges/{ch_id}").json()
        except (TwinError, httpx.TransportError):
            return None
        left, status = ch.get("attempts_left"), ch.get("status")
        if status == "solved" or (isinstance(left, (int, float)) and left < before):
            body = {"correct": status == "solved", "reason": "reply lost in transit; outcome read from the task state",
                    "score": ch.get("score"), "attempts_left": left, "status": status, "recovered": True}
            return httpx.Response(200, json=body)
        return None

    # ---- runs --------------------------------------------------------------------------------------------------

    def start(self, challenge: str) -> "TwinSession":
        r = self.request("POST", f"/v1/challenges/{challenge}/start").json()
        self.session_challenge[r["id"]] = challenge
        self.attempts_left[r["id"]] = (r.get("challenge") or {}).get("attempts_left")
        return TwinSession(self, r["id"], r["challenge"]["clock"], r["challenge"])

    def restart(self, challenge: str) -> "TwinSession":
        """Start a practice task again with the next seed (documented ``POST .../restart``)."""
        r = self.request("POST", f"/v1/challenges/{challenge}/restart").json()
        self.session_challenge[r["id"]] = challenge
        self.attempts_left[r["id"]] = (r.get("challenge") or {}).get("attempts_left")
        return TwinSession(self, r["id"], r["challenge"]["clock"], r["challenge"])

    def open_sessions(self) -> list[dict]:
        return self.request("GET", "/v1/sessions").json()["sessions"]

    def adopt(self, challenge: str, not_ids: set[str] | frozenset = frozenset()) -> "TwinSession | None":
        """The open session of ``challenge`` that this operator already holds, or None.

        For a start whose reply was lost: the server takes 10 to 100 s to open a run when it is busy and the
        connection is cut after about 30 s, but the session is made all the same (seen on Dec 15).
        """
        if not self.allow_scoring and not is_practice_id(challenge):
            raise ScoringGuardError(f"refused to adopt a session of '{challenge}': it is a scoring task")
        for s in self.open_sessions():
            if s.get("challenge") == challenge and s.get("id") not in not_ids:
                ch = self.challenge(challenge)
                self.session_challenge[s["id"]] = challenge
                self.attempts_left[s["id"]] = ch.get("attempts_left")
                return TwinSession(self, s["id"], s.get("clock") or ch.get("clock"), ch)
        return None

    def open_run(self, challenge: str, fresh: bool = False, wait_s: float = 180.0, poll_s: float = 1.0) -> "TwinSession":
        """``start`` (or ``restart`` with ``fresh``) that survives a lost reply: the start is never sent twice;
        instead the operator's sessions are polled until the new session of ``challenge`` shows up."""
        import httpx
        old: set[str] = set()
        if fresh:
            try:
                old = {s["id"] for s in self.open_sessions() if s.get("challenge") == challenge}
            except (TwinError, httpx.TransportError):
                pass
        try:
            return self.restart(challenge) if fresh else self.start(challenge)
        except (httpx.TransportError, TwinError) as e:
            if isinstance(e, TwinError) and e.status not in (502, 504, 524):
                raise
            first = e
        self.transport_drops += 1
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            time.sleep(poll_s)
            try:
                s = self.adopt(challenge, not_ids=old)
            except (TwinError, httpx.TransportError):
                continue
            if s is not None:
                return s
        raise first

    def drop_practice_sessions(self, challenges: set[str] | None = None) -> list[str]:
        """Give up this operator's open sessions of practice tasks (all of them, or those of ``challenges``).

        An operator may hold two sessions, and a challenge session ends only by submitting or giving up: a practice
        session left behind by an interrupted run, or by a wrong answer with attempts left, blocks the next start
        with a 429. Practice runs score nothing, so giving up costs nothing. Scoring sessions are never touched.
        """
        gone = []
        for s in self.open_sessions():
            ch = s.get("challenge") or ""
            if not is_practice_id(ch) or (challenges is not None and ch not in challenges):
                continue
            self.session_challenge.setdefault(s["id"], ch)
            try:
                self.request("POST", f"/v1/sessions/{s['id']}/give-up")
                gone.append(ch)
            except Exception:
                pass
        return gone

    def session(self, specimen=None, seed=None):       # type: ignore[override]
        raise ForbiddenRouteError("semhunt does not open sandbox sessions")

    def close_stale_sandboxes(self) -> list[str]:
        """Close this operator's sandbox sessions that an interrupted script left open (a session with no
        challenge is a sandbox: it has no score). One open sandbox blocks the next with a 429 for 15 minutes."""
        gone = []
        for s in self.open_sessions():
            if s.get("challenge") is None and s.get("id"):
                self.sandbox_ids.add(s["id"])
                self.request("DELETE", f"/v1/sessions/{s['id']}")
                gone.append(s["id"])
        return gone

    def sandbox(self, specimen: str, seed: int) -> "TwinSession":
        """Open the operator's one unscored sandbox session (the guide: "You can use any public specimen and seed.
        Use it for practice and to train an agent"). Solvers never call this; it is for experiments that compare
        the server's rendering of a known specimen with the local page (scripts/sandbox_twin.py). Close it with
        ``session.close()``; the server also closes it after 15 min without requests."""
        r = self.request("POST", "/v1/sessions", json={"specimen": specimen, "seed": int(seed)}).json()
        self.sandbox_ids.add(r["id"])
        return TwinSession(self, r["id"], r["clock"])


class TwinSession(_Session):
    """A run's session with the ``Instrument`` surface (``wait`` replies carry read-outs, controls and run)."""

    def image(self) -> np.ndarray:
        return super().image()

    def submit(self, **answer):
        v = super().submit(**answer)
        if isinstance(v, dict) and "attempts_left" in v:
            self.client.attempts_left[self.id] = v["attempts_left"]
        return v

    def state(self) -> dict:
        return super().state()


def connect(url: str | None = None, allow_scoring: bool = False, timeout: float = 120.0) -> GuardedClient:
    """Client for the server in ``SEMTWIN_URL`` (default: the hackathon server) with the key from the environment."""
    return GuardedClient(url or os.environ.get(URL_ENV) or DEFAULT_URL, load_key(), timeout=timeout,
                         allow_scoring=allow_scoring)


def public_info(url: str | None = None, timeout: float = 30.0) -> dict:
    """``GET /v1/info``: needs no key."""
    return _Client.info(url or os.environ.get(URL_ENV) or DEFAULT_URL, timeout=timeout)
