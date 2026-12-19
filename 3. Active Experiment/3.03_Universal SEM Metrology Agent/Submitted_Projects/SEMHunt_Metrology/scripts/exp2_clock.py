"""Practice: does the run's wall clock advance while the client is idle?"""
import sys, time
from lab import open_run
t = open_run(sys.argv[1] if len(sys.argv) > 1 else "try-hunt-particle-find", tag="exp2clock")
r0 = t.state()["run"]; print("on return:", r0)
time.sleep(1.0); r1 = t.state()["run"]; print("after 1 s idle:", round(r1["wall_used"] - r0["wall_used"], 2))
time.sleep(8.0); r2 = t.state()["run"]; print("after 8 s idle:", round(r2["wall_used"] - r1["wall_used"], 2))
time.sleep(25.0); r3 = t.state()["run"]; print("after 25 s idle:", round(r3["wall_used"] - r2["wall_used"], 2))
for i in range(5):
    t.readouts()
r4 = t.state()["run"]; print("after 5 quick reads:", round(r4["wall_used"] - r3["wall_used"], 2))
print(r4)
