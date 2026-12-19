"""Safe wrapper around a `semtwin.Session` (sandbox or scored run).

Every module talks to the microscope through `Instrument`, never the raw session.
It adds: client-side rate limiting, retries that never kill a run on a busy server, a time/dose/action
ledger, and a touch-alarm guard on working-distance / stage-z changes.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from microscopy import config

DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
WRITE_CALLS = {"set", "act", "submit"}  # count against the run's action budget; wait does not
NOT_IDEMPOTENT = {"act"}  # resent only if the request surely never reached the server
HTTP_REQUESTS = {"acquire": 3}  # HTTP requests per call, for the rate limiter (acquire: readouts? + wait + image)
FRAME_MARGIN_S = 0.05  # extra instrument time after a frame, as semtwin's Session.acquire
# Controls that cannot change the frame time (scan time = pixels x dwell). Setting any other key forgets the cached
# frame time; acquire also checks the frame time the wait reports, so a wrong entry here costs one extra wait, not a frame.
FRAME_TIME_SAFE = {"focus", "stigX", "stigY", "stageX", "stageY", "mag", "srot", "rot", "tilt", "brightness",
                   "contrast", "gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY", "bsX", "bsY"}


def _transport_error(e: BaseException) -> tuple[bool, bool]:
    """(is a network error, the request surely never reached the server)."""
    try:
        import httpx
    except ImportError:  # pragma: no cover - semtwin depends on httpx
        return False, False
    if not isinstance(e, httpx.TransportError):
        return False, False
    return True, isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))


def retry_pause(call: str, e: BaseException) -> float | None:
    """Seconds to wait before resending `call` after error `e`, or None if it must not be resent.

    429 / 503 (rate_limited, busy, capacity) mean the server did not process the request: always resend,
    after Retry-After. session_limit needs a state change first, so it is not retried here.
    Network errors and 502 / 504 may or may not have reached the server: resend, except a non-idempotent
    call (`act`) unless the connection was never made.
    """
    status, code = getattr(e, "status", None), getattr(e, "code", None)
    if status in (429, 503):
        return None if code == "session_limit" else float(getattr(e, "retry_after", None) or 1.0)
    is_transport, not_sent = _transport_error(e)
    if is_transport or status in (502, 504):
        if call in NOT_IDEMPOTENT and not not_sent:
            return None
        return config.TRANSPORT_RETRY_PAUSE_S
    return None


def retry_setup(fn, what: str, max_s: float | None = None):
    """Call `fn()` (open a session / start a run), resending on retryable errors for up to `max_s` seconds."""
    deadline = time.monotonic() + (config.CONNECT_RETRY_S if max_s is None else max_s)
    while True:
        try:
            return fn()
        except Exception as e:
            pause = retry_pause(what, e)
            if pause is None or time.monotonic() + pause > deadline:
                raise
            print(f"{what}: {e}; retrying in {pause:.0f} s")
            time.sleep(pause)


class RawSession(Protocol):
    """Subset of semtwin.Session we rely on (see docs/COMPETITION.md)."""

    def schema(self) -> dict: ...
    def get(self) -> dict: ...
    def set(self, **values: Any) -> dict: ...
    def act(self, name: str) -> dict: ...
    def wait(self, seconds: float) -> dict: ...
    def readouts(self) -> dict: ...
    def state(self) -> dict: ...
    def acquire(self) -> tuple[np.ndarray, dict]: ...
    def submit(self, **answer: Any) -> dict: ...


class TouchAlarmRisk(RuntimeError):
    """Raised instead of sending a change that could trip the touch alarm."""


class RunBudgetSpent(RuntimeError):
    """Raised instead of sending a request the run cannot afford: past the stop time, or a write that would leave no
    action for the submit. Stages do not catch it, so the stage fails soft and `finalize` still submits."""


@dataclass
class Ledger:
    """Running totals the orchestrator and dashboard read."""

    started: float = field(default_factory=time.monotonic)
    requests: int = 0
    writes: int = 0
    images: int = 0
    calls: dict[str, int] = field(default_factory=dict)  # requests per call kind (acquire, set, wait, readouts, ...)
    maybe_writes: int = 0  # writes that failed after reaching the server (e.g. 422 refused): it may count them
    dose_est_C: float = 0.0  # our estimate: probeCurrent * frameTime per acquire
    touch_alarms: int = 0
    retries: int = 0  # requests resent after a retryable error
    stalled_s: float = 0.0  # wall time lost to failed requests + retry pauses
    # Where the time goes. The server counts wall time minus its engine waits, so what counts is mostly OUR side:
    # client_s (our code between requests), limiter_s and the non-engine part of call_s (network, server overhead).
    call_s: float = 0.0  # inside requests (the session's HTTP calls; offline: the fake's rendering)
    calls_s: dict[str, float] = field(default_factory=dict)  # call_s per call kind
    limiter_s: float = 0.0  # our rate limiter's sleeps
    retry_pause_s: float = 0.0  # sleeps before resending a failed request
    events: list[dict] = field(default_factory=list)
    run: dict | None = None  # latest server-side run budget (scored runs only)
    sink: Any = field(default=None, repr=False)  # callable(kind, data): Instrument routes it to microscopy.trace

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    @property
    def run_s(self) -> float:
        """Time that counts for the score: the server's run clock if a reply reported it, else our own. Ours runs
        ahead of the server's (it leaves out time spent waiting for its engine), so ours is the safe side."""
        return float((self.run or {}).get("time_used", self.elapsed_s))

    @property
    def client_s(self) -> float:
        """Wall time outside requests and our own sleeps: our code (solvers, tracing, LLM calls) between requests."""
        return max(self.elapsed_s - self.call_s - self.limiter_s - self.retry_pause_s, 0.0)

    def snapshot(self) -> dict:
        run = self.run or {}
        return {"requests": self.requests, "writes": self.writes, "images": self.images,
                "touch_alarms": self.touch_alarms, "retries": self.retries,
                "stalled_s": round(self.stalled_s, 3), "elapsed_s": round(self.elapsed_s, 3), "calls": dict(self.calls),
                "call_s": round(self.call_s, 3), "client_s": round(self.client_s, 3), "limiter_s": round(self.limiter_s, 3),
                "calls_s": {k: round(v, 3) for k, v in self.calls_s.items()},
                "time_used": run.get("time_used"), "wall_used": run.get("wall_used")}

    def log(self, kind: str, **data: Any) -> None:
        """Record an event. `module=`, `image=`, `confidence=`, `why=` are trace fields (see microscopy.trace)."""
        self.events.append({"t": round(self.elapsed_s, 3), "kind": kind,
                            **{k: v for k, v in data.items() if k != "image"}})
        if self.sink is not None:
            self.sink(kind, dict(data))


class Instrument:
    def __init__(self, session: RawSession, max_rps: float = 15.0, wd_margin_m: float = 2e-4) -> None:
        self.s = session
        # Token bucket: the server allows 20 requests/s with bursts of 40. We refill at max_rps and hold up to
        # RATE_BURST tokens, so a request only waits once a burst is used up (the old fixed 1/max_rps gap per request
        # could wait even when the server would have taken it).
        self.max_rps = max_rps
        self._tokens = float(config.RATE_BURST)
        self._refilled = time.monotonic()
        self.wd_margin_m = wd_margin_m  # keep wd at least this far above wdMin
        self.ledger = Ledger()
        self.ledger.sink = self._trace
        # Stop resending (and raise) once ledger.elapsed_s passes this; submit uses SUBMIT_RETRY_UNTIL_S.
        self.retry_until_s = config.RETRY_UNTIL_S
        # Actions refused locally (the harness blocks the sandbox autos while a solver runs, to mimic a scored run).
        self.blocked_actions: set[str] = set()
        self._alarm_was_on = False
        self._frame_time: float | None = None  # last frameTime the server reported; None = unknown
        # Run budget guard (see _guard): on by itself in a scored run; orchestrator.run_stages turns it on for sandbox
        # and offline runs too. Off for data-collection scripts, whose sandbox sessions run longer than one challenge.
        self.budget_guard = isinstance(getattr(session, "challenge", None), dict)
        # With the guard on, every request but submit is refused once ledger.run_s passes this (the orchestrator lowers
        # it for the stages before the last one), so no stage can run the clock out before the submit.
        self.stop_at_s = config.HARD_STOP_S

    def _trace(self, kind: str, data: dict) -> None:
        from microscopy import trace

        module = data.pop("module", "instrument")
        image = data.pop("image", None)
        confidence = data.pop("confidence", None)
        why = data.pop("why", "")
        trace.get().emit(module, kind, params=data, image=image, confidence=confidence, why=why,
                         ledger=self.ledger.snapshot(), dose_C=self.ledger.dose_est_C)

    # ---- budget -----------------------------------------------------------
    def action_budget(self) -> int:
        """Actions (set/act/submit) the run allows: the scored run's challenge entry says so, else ACTION_BUDGET."""
        ch = getattr(self.s, "challenge", None)
        budget = (ch.get("budget") or {}).get("actions") if isinstance(ch, dict) else None
        return int(budget) if isinstance(budget, (int, float)) and budget > 0 else config.ACTION_BUDGET

    def writes_left(self) -> int:
        """Non-submit writes still allowed: the last ACTION_RESERVE actions are kept for the submit."""
        used = self.ledger.writes + self.ledger.maybe_writes
        return max(self.action_budget() - config.ACTION_RESERVE - used, 0)

    def _guard(self, name: str) -> None:
        """Refuse a request the run cannot afford (RunBudgetSpent). submit is never refused."""
        if name == "submit" or not self.budget_guard:
            return
        t = self.ledger.run_s
        if t >= self.stop_at_s:
            why = f"run clock {t:.0f} s reached the stop at {self.stop_at_s:.0f} s"
        elif name in WRITE_CALLS and self.writes_left() <= 0:
            why = (f"{self.ledger.writes + self.ledger.maybe_writes} of {self.action_budget()} actions used; "
                   f"the last {config.ACTION_RESERVE} are kept for the submit")
        else:
            return
        self.ledger.log("budget_guard", call=name, why=why)
        raise RunBudgetSpent(f"{name} refused: {why}")

    # ---- plumbing ---------------------------------------------------------
    def _call(self, name: str, fn, *args, **kwargs):
        """Send one request. A busy server never ends the run: retryable errors are resent (no attempt
        limit) until retry_until_s (SUBMIT_RETRY_UNTIL_S for submit); only then the error is raised.
        A request the run's time or action budget cannot afford is not sent (RunBudgetSpent)."""
        self._guard(name)
        until_s = config.SUBMIT_RETRY_UNTIL_S if name == "submit" else self.retry_until_s
        while True:
            self._take(HTTP_REQUESTS.get(name, 1))
            t0 = time.monotonic()
            self.ledger.requests += 1
            self.ledger.calls[name] = self.ledger.calls.get(name, 0) + 1
            try:
                out = fn(*args, **kwargs)
            except Exception as e:  # semtwin.TwinError carries status, code, retry_after
                self._timed(name, t0)
                status, code = getattr(e, "status", None), getattr(e, "code", None)
                if name in WRITE_CALLS and status not in (429, 503) and not _transport_error(e)[1]:
                    self.ledger.maybe_writes += 1  # reached the server, which may have counted it (live: 422 refused)
                pause = retry_pause(name, e)
                left_s = until_s - self.ledger.elapsed_s
                if pause is not None and left_s > 0:
                    pause = min(pause, left_s)
                    self.ledger.retries += 1
                    if status != 429:  # rate-limit retries are routine; log the slow ones
                        self.ledger.log("retry", call=name, status=status, code=code or type(e).__name__,
                                        pause_s=round(pause, 2), call_s=round(time.monotonic() - t0, 2))
                    time.sleep(pause)
                    self.ledger.retry_pause_s += pause
                    self.ledger.stalled_s += time.monotonic() - t0
                    continue
                self.ledger.log("error", call=name, status=status, code=code or type(e).__name__,
                                gave_up=pause is not None)
                raise
            self._timed(name, t0)
            if name in WRITE_CALLS:
                self.ledger.writes += 1
            if isinstance(out, dict):
                self._absorb(out)
            return out

    def _take(self, n: int) -> None:
        """Rate limiter: spend n tokens, sleeping only if the bucket is empty."""
        now = time.monotonic()
        self._tokens = min(float(config.RATE_BURST), self._tokens + (now - self._refilled) * self.max_rps)
        self._refilled = now
        self._tokens -= n
        if self._tokens < 0:
            pause = -self._tokens / self.max_rps
            time.sleep(pause)
            self.ledger.limiter_s += pause

    def _timed(self, name: str, t0: float) -> None:
        dt = time.monotonic() - t0
        self.ledger.call_s += dt
        self.ledger.calls_s[name] = self.ledger.calls_s.get(name, 0.0) + dt

    def _absorb(self, payload: dict) -> None:
        """Pick run budget + touch alarm out of any reply that carries them."""
        if run := payload.get("run"):
            self.ledger.run = run
        ro = payload.get("readouts", payload)
        if ro.get("frameTime") is not None:
            self._frame_time = float(ro["frameTime"])
        alarm = bool(ro.get("touchAlarm", False))
        if alarm and not self._alarm_was_on:
            self.ledger.touch_alarms += 1
            self.ledger.log("TOUCH_ALARM", stage=ro.get("stage"))
        self._alarm_was_on = alarm

    # ---- reads ------------------------------------------------------------
    def schema(self) -> dict:
        return self._call("schema", self.s.schema)

    def readouts(self) -> dict:
        return self._call("readouts", self.s.readouts)

    def controls(self) -> dict:
        """Current control values (SI): GET /controls."""
        return self._call("controls", self.s.get)

    def state(self) -> dict:
        """{"readouts": ..., "controls": ...} in one request."""
        return self._call("state", self.s.state)

    def _scan(self) -> tuple[np.ndarray, dict]:
        """One frame on the simulated clock without semtwin's extra /readouts call (live: ~0.19 s of ~1.75 s).

        Session.acquire reads frameTime before every wait. We reuse the last frameTime the server reported, and the
        wait's own readouts say whether the frame took longer: then we wait the rest before taking the image.
        """
        ft = self._frame_time if self._frame_time is not None else float(self.s.readouts()["frameTime"])
        waited = min(ft + FRAME_MARGIN_S, 60.0)
        reply = self.s.wait(waited)
        self._absorb(reply)  # the whole reply: a scored run's `run` (time_used, wall_used) sits next to the readouts
        ro = reply["readouts"]
        need = min(float(ro.get("frameTime", ft)) + FRAME_MARGIN_S, 60.0)
        if need > waited + 1e-9:
            reply = self.s.wait(need - waited)
            self._absorb(reply)
            ro = reply["readouts"]
        return self.s.image(), ro

    def acquire(self) -> tuple[np.ndarray, dict]:
        fast = (getattr(self.s, "clock", None) or {}).get("mode") == "simulated" and hasattr(self.s, "image")
        img, ro = self._call("acquire", self._scan if fast else self.s.acquire)
        self._absorb(ro)
        dose = float(ro.get("probeCurrent") or 0.0) * float(ro.get("frameTime") or 0.0)
        self.ledger.images += 1
        self.ledger.dose_est_C += dose
        img = np.asarray(img, dtype=np.uint16)
        st = ro.get("stage") or {}
        self.ledger.log("acquire", mag=ro.get("mag"), focus=ro.get("focus"), stage_x=st.get("x"), stage_y=st.get("y"),
                        dose=dose, image=img)
        return img, ro

    # ---- writes -----------------------------------------------------------
    def set(self, **values: Any) -> dict:
        if "wd" in values:
            wd_min = self.readouts().get("wdMin")
            if wd_min is not None and values["wd"] < wd_min + self.wd_margin_m:
                raise TouchAlarmRisk(f"wd={values['wd']:.3e} too close to wdMin={wd_min:.3e}")
        if not set(values) <= FRAME_TIME_SAFE:
            self._frame_time = None
        out = self._call("set", self.s.set, **values)
        self.ledger.log("set", **values)
        return out

    def act(self, name: str) -> dict:
        if name in self.blocked_actions:
            raise PermissionError(f"action {name!r} is locked in scored runs (blocked by the harness)")
        self._frame_time = None  # an action may change the scan
        out = self._call("act", self.s.act, name)
        self.ledger.log("act", name=name)
        return out

    def wait(self, seconds: float) -> dict:
        return self._call("wait", self.s.wait, min(max(seconds, 0.001), 60.0))

    def move_to(self, x: float, y: float) -> dict:
        lim = 6e-4
        if abs(x) > lim or abs(y) > lim:
            raise ValueError(f"stage target ({x:.2e}, {y:.2e}) outside ±{lim} m")
        return self.set(stageX=x, stageY=y)

    def submit(self, **answer: Any) -> dict:
        out = self._call("submit", self.s.submit, **answer)
        self.ledger.log("SUBMIT", answer=answer, result=out)
        return out


def key_name() -> str:
    """Which environment variable holds the operator key for this process: SEMTWIN_KEY, or the one named in
    SEMTWIN_KEY_NAME (e.g. SEMTWIN_KEY2). Each operator key has its own sandbox and its own one attempt per challenge,
    so the choice is explicit and never falls back to another key."""
    return os.environ.get("SEMTWIN_KEY_NAME") or "SEMTWIN_KEY"


def client():
    """semtwin.Client from SEMTWIN_URL and the operator key named by key_name() (.env is loaded)."""
    from dotenv import load_dotenv
    from semtwin import Client  # installed from the organisers' repo

    load_dotenv()
    name = key_name()
    if not name.startswith("SEMTWIN_KEY"):
        raise SystemExit(f"SEMTWIN_KEY_NAME={name!r} is not a SEMTWIN_KEY* variable")
    key = os.environ.get(name)
    if not key:
        raise SystemExit(f"{name} not set. Run `uv run python scripts/register.py` or edit .env")
    return Client(os.environ.get("SEMTWIN_URL", DEFAULT_URL), key)


def connect(
    specimen: str | None = None,
    seed: int | None = None,
    challenge: str | None = None,
    replace_sandbox: bool = True,
) -> Instrument:
    """Open a sandbox (specimen/seed) or a scored run (challenge id) and wrap it.

    Only 1 sandbox per operator is allowed. With replace_sandbox=True an existing
    sandbox (e.g. one left open in the browser viewer) is closed first.
    """
    from semtwin import TwinError

    c = client()
    if challenge is not None:  # start resumes the run if already started, so resending it is safe
        return Instrument(retry_setup(lambda: c.start(challenge), "start"))

    kwargs = {k: v for k, v in {"specimen": specimen, "seed": seed}.items() if v is not None}
    try:
        sess = retry_setup(lambda: c.session(**kwargs), "open sandbox")
    except TwinError as e:
        if e.code != "session_limit" or not replace_sandbox:
            raise
        for old in retry_setup(c.sessions, "list sessions"):
            if old.challenge is None:  # never touch scored runs
                print(f"closing existing sandbox {old.id}")
                retry_setup(old.close, "close sandbox")
        sess = retry_setup(lambda: c.session(**kwargs), "open sandbox")
    return Instrument(sess)
