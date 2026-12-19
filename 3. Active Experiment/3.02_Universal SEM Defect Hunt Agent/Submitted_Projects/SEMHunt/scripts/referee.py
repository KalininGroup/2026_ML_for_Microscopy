"""Practice runs on the server, one after the other, with what the server counted. python scripts/referee.py <task> [n]"""
import sys, time, json
from semhunt.harness import practice_run
task = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
ok = 0
for i in range(n):
    t = time.time()
    r = practice_run(task)
    b = r.get("budget", {}); cl = b.get("clock_log") or []
    span = (cl[-1][0] - cl[0][0], cl[-1][1] - cl[0][1]) if len(cl) > 1 else (0, 0)
    calls = b.get("actions_used", 0) + b.get("waits", 0) + b.get("images", 0) + b.get("reads", 0)
    ok += bool(r.get("correct"))
    print(time.strftime("%H:%M:%S"), task, "OK " if r.get("correct") else "BAD", r.get("reason"), "| specimen", r.get("specimen"), "| counted %.1f s" % (r.get("wall_used") or -1),
          "| calls", calls, "frames", b.get("images"), "| between first and last wait: ours %.1f s, counted %.1f s" % span, "| drops", r.get("drops"), "| run took %.0f s" % (time.time() - t), flush=True)
    if r.get("traceback"): print(r["traceback"][-800:])
print(f"{ok}/{n}")
