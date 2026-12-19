"""Referee and server-health log: practice runs of every task in turn, one every few minutes, each in a fresh process
(so the latest solver code is used). One line per run in runs/health.jsonl.

    SEMTWIN_API_KEY=... python scripts/rotate.py [hours] [minutes between runs] [task,task,...]
"""
import json, subprocess, sys, time
from pathlib import Path
hours = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
every = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 240.0
TASKS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["particle-find", "particle-size", "pad-crack", "gap-particle", "track-crack", "track-short",
                                                         "patch-etched", "patch-unetched", "cone-angle"]
ONE = r'''
import json, sys, time
from semhunt.harness import practice_run
task = sys.argv[1]
r = practice_run(task)
b = r.get("budget", {}); cl = b.get("clock_log") or []
lat = []
try:
    import glob
    d = sorted(glob.glob("runs/*practice-" + task))[-1]
    lat = [json.loads(l)["latency_s"] for l in open(d + "/trace.jsonl") if '"type": "call"' in l]
except Exception:
    d = None
lat = sorted(lat) or [0.0]
print("RESULT " + json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "opened": bool(r.get("opened")), "correct": bool(r.get("correct")),
      "reason": str(r.get("reason"))[:160], "specimen": r.get("specimen"), "counted_s": r.get("wall_used"), "actions": b.get("actions_used"),
      "calls": (b.get("actions_used") or 0) + (b.get("waits") or 0) + (b.get("images") or 0) + (b.get("reads") or 0), "frames": b.get("images"),
      "own_s": round((b.get("wall_s") or 0) - (b.get("call_wall_s") or 0), 2), "lat_median": round(lat[len(lat) // 2], 2), "lat_max": round(lat[-1], 2),
      "stalls": sum(1 for v in lat if v > 8), "drops": r.get("drops"), "folder": d,
      "overlapped": b.get("overlapped"), "overtaken": b.get("overtaken"), "second_pass": r.get("second_pass")}))
'''
end = time.time() + hours * 3600
out = Path("runs/health.jsonl"); out.parent.mkdir(exist_ok=True)
i = 0
while time.time() < end:
    task = TASKS[i % len(TASKS)]; i += 1
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", ONE, task], capture_output=True, text=True, timeout=900)
        line = next((l[7:] for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        row = json.loads(line) if line else {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "opened": False, "correct": False,
                                             "reason": "no result: " + (p.stderr or p.stdout)[-300:]}
    except subprocess.TimeoutExpired:
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "opened": False, "correct": False, "reason": "process timed out after 900 s"}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row.get(k) for k in ("time", "task", "correct", "reason", "counted_s", "calls", "lat_median", "lat_max", "drops", "overlapped", "overtaken")}), flush=True)
    if "no restarts left" in str(row.get("reason")):
        # a practice challenge can be started 1000 times for each key (server, Dec 16: "409: no restarts left for
        # this challenge" at tries = 1000): that task is over for this key
        TASKS = [t for t in TASKS if t != task]
        print(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "note": "no practice starts left for this key: task dropped from the rotation"}), flush=True)
        if not TASKS:
            break
    time.sleep(max(5.0, every - (time.time() - t0)))
