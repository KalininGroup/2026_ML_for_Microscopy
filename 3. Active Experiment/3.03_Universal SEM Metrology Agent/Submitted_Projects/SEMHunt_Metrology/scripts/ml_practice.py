"""One server practice run of a metalens task that survives a dropped start.

The server can take longer to open a metalens run than the connection stays up: ``start``/``restart`` then fails
with a dropped connection although the session is created a little later. ``harness.practice_run`` gives up at that
point. This driver makes the same single start (or restart) call and, if the connection drops, watches the
operator's open sessions (read only, every 10 s for up to 3 min) for a session of that practice task and adopts it.
Practice ids only (asserted); no start is repeated.

Usage: SEMTWIN_API_KEY=... .venv/bin/python scripts/ml_practice.py patch-unetched
"""
import sys
import time

import httpx

from semhunt import harness
from semhunt.client import TwinSession, connect, is_practice_id
from semhunt.tasks import resolve

key = sys.argv[1]
assert key in ("patch-etched", "patch-unetched", "cone-angle"), "metalens tasks only"
if "--stig3" in sys.argv:          # experiment: a third stigmation pass at the measurement pixel (its A0 = what pass 2 left)
    import semhunt.solvers.cone as cone_mod
    cone_mod.STIG_PASSES = tuple(cone_mod.STIG_PASSES) + ((0.004, 0.04, 3e-6),)
    print("cone stigmation passes:", cone_mod.STIG_PASSES, flush=True)
spec, _ = resolve(key)
harness.solver_for(key)              # import the solver (and scipy) before the server's clock starts
task = spec.practice_id
assert is_practice_id(task), task
c = connect()
c.drop_practice_sessions({task})
ch = c.challenge(task)
t0 = time.monotonic()
s = None
try:
    s = c.restart(task) if ch["status"] != "available" else c.start(task)
except httpx.TransportError as e:
    print(f"start dropped after {time.monotonic() - t0:.0f} s ({type(e).__name__}); watching open sessions", flush=True)
    for _ in range(18):
        time.sleep(10)
        mine = [x for x in c.open_sessions() if x.get("challenge") == task]
        if mine:
            x = mine[0]
            c.session_challenge[x["id"]] = task
            info = c.challenge(task)
            c.attempts_left[x["id"]] = info.get("attempts_left")
            s = TwinSession(c, x["id"], x.get("clock") or info.get("clock"), info)
            print(f"adopted the session {time.monotonic() - t0:.0f} s after the start call", flush=True)
            break
if s is None:
    print("no session: run not opened")
    sys.exit(1)
ch = {**ch, **{k: v for k, v in s.challenge.items() if k in ("status", "tries", "attempts_left")}}
out = harness.run_on(s, ch, key, harness._folder("runs", "practice", key), False, None, t0=t0)
try:
    c.drop_practice_sessions({task})
except Exception:
    pass
v = out.get("verdict") or {}
harness._ledger("runs", {"task": key, "kind": "practice", "correct": bool(v.get("correct")), "reason": v.get("reason", out.get("reason")),
                         "wall_used": (out["budget"].get("server_run") or {}).get("wall_used"),
                         "actions": out["budget"]["actions_used"], "tries": ch.get("tries")})
print(key, "correct" if v.get("correct") else "WRONG", v.get("reason"), "| answer", out.get("answer"),
      "| actions", out["budget"]["actions_used"], "sim", out["budget"].get("sim_s"), "| folder", out.get("folder"))
