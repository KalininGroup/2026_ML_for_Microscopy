"""Practice: latency of each call type on a warm connection, and where the page renders."""
import sys, time, json, statistics as S
from lab import open_run
t = open_run(sys.argv[1] if len(sys.argv) > 1 else "try-hunt-particle-find", tag="exp3lat")
c, sid = t.client, t.inst.id
print("ping:", c.request("GET", f"/v1/sessions/{sid}/ping").json())
def tm(fn, n=6):
    xs = []
    for _ in range(n):
        a = time.monotonic(); fn(); xs.append(time.monotonic() - a)
    return f"min {min(xs):.3f} med {S.median(xs):.3f} max {max(xs):.3f}"
print("readouts", tm(lambda: c.request("GET", f"/v1/sessions/{sid}/readouts")))
print("state   ", tm(lambda: c.request("GET", f"/v1/sessions/{sid}/state")))
print("image   ", tm(lambda: c.request("GET", f"/v1/sessions/{sid}/image"), 4), len(c.request("GET", f"/v1/sessions/{sid}/image").content), "bytes")
print("wait .05", tm(lambda: c.request("POST", f"/v1/sessions/{sid}/wait", json={"seconds": 0.05})))
print("wait 0.5", tm(lambda: c.request("POST", f"/v1/sessions/{sid}/wait", json={"seconds": 0.5}), 3))
print("wait 1.3", tm(lambda: c.request("POST", f"/v1/sessions/{sid}/wait", json={"seconds": 1.3}), 3))
print("http version:", c.request("GET", "/v1/me").http_version)
print(t.state().get("run"))
