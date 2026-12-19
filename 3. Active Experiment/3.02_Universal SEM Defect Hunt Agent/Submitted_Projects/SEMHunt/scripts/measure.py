"""First contact: time the API calls of one practice run and save what the instrument reports.

Usage: SEMTWIN_API_KEY=... python scripts/measure.py [practice-task-id]
Practice ids only (the guarded client refuses anything else).
"""
import json, sys, time
from pathlib import Path

from semhunt.client import connect
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace

task = sys.argv[1] if len(sys.argv) > 1 else "try-hunt-particle-find"
out = Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-measure-" + task)
tr = Trace(out, echo=True)
c = connect()
T = {}

def timed(name, fn):
    t = time.monotonic(); r = fn(); T.setdefault(name, []).append(round(time.monotonic() - t, 3)); return r

print(timed("me", c.me))
ch = timed("challenge", lambda: c.challenge(task))
json.dump(ch, open(out / "challenge.json", "w"), indent=1)
print("status", ch["status"], "tries", ch.get("tries"), "start", ch["start"]["controls"])
t0 = time.monotonic()
s = timed("start", lambda: (c.restart(task) if ch["status"] not in ("available", "open") else c.start(task)))
print("session opened in", T["start"], "entry", {k: s.challenge.get(k) for k in ("status", "tries", "attempts_left")})
t = Tracked(s, Limits.from_challenge(ch), tr, timing=ch["timing"], t0_wall=t0)
st = timed("state", t.state)
print("run block right after start:", st.get("run"))
json.dump(st, open(out / "state0.json", "w"), indent=1)
sch = timed("schema", t.schema)
json.dump(sch, open(out / "schema.json", "w"), indent=1)
print("controls:", [x["key"] for x in sch["controls"]])
print("actions:", sch["actions"])
img = timed("image", lambda: t.image("as found, no wait"))
for i in range(3):
    timed("readouts", t.readouts)
w = timed("wait", lambda: t.wait(st["readouts"]["frameTime"] + 0.05, "one frame as found"))
print("run block after first wait:", w.get("run"))
img = timed("image", lambda: t.image("as found, one frame"))
st2 = timed("state", t.state)
print("run:", st2.get("run"))
print("timings:", json.dumps(T))
tr.write_run({"task": task, "timings": T, "summary": t.summary()})
tr.close()
