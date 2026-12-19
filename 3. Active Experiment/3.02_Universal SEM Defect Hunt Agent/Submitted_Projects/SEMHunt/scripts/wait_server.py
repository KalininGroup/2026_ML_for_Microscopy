"""Try one practice run every ten minutes until the server opens a run; print the result and stop."""
import sys, time
from semhunt.harness import practice_run
task = sys.argv[1] if len(sys.argv) > 1 else "particle-size"
for i in range(30):
    r = practice_run(task)
    print(time.strftime("%H:%M:%S"), "opened" if r.get("opened") else "not opened", r.get("reason"), flush=True)
    if r.get("opened"):
        print({k: r.get(k) for k in ("correct", "reason", "answer", "wall_used", "drops", "tries")}, r["budget"], flush=True)
        if r.get("traceback"):
            print(r["traceback"])
        break
    time.sleep(600)
