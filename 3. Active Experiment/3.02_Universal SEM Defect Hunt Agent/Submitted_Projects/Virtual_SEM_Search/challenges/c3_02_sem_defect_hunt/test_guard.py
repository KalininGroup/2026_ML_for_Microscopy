"""Offline tests of scored_run.py: no key, no network. A fake client stands in for the server.

    python test_guard.py
"""
import io
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import scored_run as S


class Server:
    """Counts the calls that would use the attempt."""

    def __init__(self, status="available", formula=S.FORMULA, timing="wall", busy=(), broken=False):
        self.started = self.sent = 0
        self.busy, self.broken = busy, broken
        self.d = dict(title="fake", status=status, attempts_left=1, restart=False, timing=timing,
                      budget=dict(time=600, actions=150, attempts=1),
                      scoring=dict(formula=formula, custom=False, base=1000, t_ref=900, alarm_penalty=50),
                      answer_format=dict(accepted_when="fake", tolerance=1, tolerance_unit="m"))

    def me(self):
        return dict(operator="fake", team="fake", competition=dict(state="open", ends=None))

    def sessions(self):
        return [mock.Mock(challenge=x) for x in self.busy]

    def challenge(self, task):
        return self.d

    def open(self, which, task, **kw):
        self.started += 1
        if self.broken:
            raise ConnectionError("the reply to the start was lost")
        server = self

        class Scope:
            wall0 = time.time()

            class s:
                state = staticmethod(lambda: dict(run=dict(time_used=80.)))

                @staticmethod
                def submit(**a):
                    server.sent += 1
                    return dict(correct=True, score=1.)
        return Scope()


def go(server, *argv, typed="", solver=lambda m: dict(x=1e-6, y=1e-6)):
    """Runs the command line against the fake server. Returns (attempt started, answer sent, exit code or message)."""
    src = compile(Path(S.__file__).read_text(), S.__file__, "exec")
    ns = dict(__name__="__main__", __file__=S.__file__)
    with tempfile.TemporaryDirectory() as tmp, mock.patch("semlib.scope.connect", lambda which: server), \
            mock.patch("semlib.scope.open_task", server.open), mock.patch("semlib.scope.open_sandbox", server.open), \
            mock.patch.dict("hunt.SOLVERS", {"hunt-pad-crack": solver}), mock.patch("builtins.input", lambda _: typed), \
            mock.patch.object(sys, "argv", ["scored_run.py", *argv]), mock.patch.object(Path, "mkdir", lambda *a, **k: None), \
            mock.patch.object(Path, "write_text", lambda *a, **k: 0), redirect_stdout(io.StringIO()):
        try:
            exec(src, ns)
            code = 0
        except SystemExit as e:
            code = e.code
    return server.started, server.sent, code


T = "hunt-pad-crack"
YES = "--use-my-only-attempt"


def fails_once():
    """A solver that fails the first time and works the second time."""
    left = [1]

    def solve(m):
        if left:
            left.pop()
            raise RuntimeError("beam lost")
        return dict(x=1e-6, y=1e-6)
    return solve


def fails(m):
    raise RuntimeError("solver failed")


if __name__ == "__main__":
    cases = [
        ("no flag: check only", go(Server(), T), (0, 0)),
        ("flag, nothing typed", go(Server(), T, YES), (0, 0)),
        ("flag, another task typed", go(Server(), T, YES, typed="hunt-cone-angle"), (0, 0)),
        ("already used", go(Server("failed"), T, YES, typed=T), (0, 0)),
        ("run already open, no --resume", go(Server("open"), T, YES, typed=T), (0, 0)),
        ("scoring rule changed", go(Server(formula="0"), T, YES, typed=T), (0, 0)),
        ("other clock", go(Server(timing="simulated"), T, YES, typed=T), (0, 0)),
        ("another session is open", go(Server(busy=[None]), T, YES, typed=T), (0, 0)),
        ("shortened flag: refused", go(Server(), T, "--use", typed=T), (0, 0)),
        ("connection lost while starting: no answer sent", go(Server(broken=True), T, YES, typed=T), (1, 0)),
        ("--resume alone", go(Server("open"), T, "--resume", typed=T), (0, 0)),
        ("solver fails: no answer sent", go(Server(), T, YES, typed=T, solver=fails), (1, 0)),
        ("answer not plausible: not sent", go(Server(), T, YES, typed=T, solver=lambda m: dict(x=5e-3, y=0.)), (1, 0)),
        ("solver fails once: solved again, one answer", go(Server(), T, YES, typed=T, solver=fails_once()), (1, 1)),
        ("flag and name typed", go(Server(), T, YES, typed=T), (1, 1)),
        ("resume an open run", go(Server("open"), T, YES, "--resume", typed=T), (1, 1))]
    bad = 0
    for name, got, want in cases:
        ok = got[:2] == want
        bad += not ok
        print("ok  " if ok else "FAIL", name, "-> started, sent:", got[:2])
    sys.exit(bad)
