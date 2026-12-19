"""Is this machine, with this key, ready for the scoring runs? Read-only: starts nothing.

    SEMTWIN_API_KEY="$(cat ~/.semtwin_keys/<key file>)" python scripts/ready.py [task ...]

For each task: the practice streak in runs/ledger.jsonl (scoring_run wants 5), the state of the scoring task for
this key (it must be "available": one attempt, no restart), and whether the scoring task differs from its practice
twin in anything public. Then the line and the machine as scoring_run's own check sees them, three times.
"""
import sys, time
from semhunt import harness
from semhunt.client import connect
from semhunt.tasks import TASKS, resolve

tasks = sys.argv[1:] or ["particle-find", "particle-size", "pad-crack", "track-crack", "track-short", "patch-etched",
                         "patch-unetched", "gap-particle", "cone-angle"]
c = connect()
ok = True
for t in tasks:
    spec, _ = resolve(t)
    streak = harness.practice_streak(t)
    ch = c.challenge(spec.scoring_id)
    diff = harness.twin_check(c, spec)
    good = streak >= 5 and ch.get("status") == "available" and not diff
    ok &= good
    print("%-15s practice streak %4d | scoring task: %-9s attempts left %s, score %s | %s%s" % (
        t, streak, ch.get("status"), ch.get("attempts_left"), ch.get("score"), "same task as its practice twin" if not diff else "DIFFERS: %s" % diff,
        "" if good else "   <-- not ready"), flush=True)
spec, _ = resolve(tasks[0])
for i in range(3):
    pf = harness.preflight(c, spec)
    good = pf["latency_s"] <= harness.PREFLIGHT_MEDIAN_S and pf["latency_p90_s"] <= harness.PREFLIGHT_P90_S and pf["load1"] <= 0.5 * pf["cpus"]
    ok &= good
    print(time.strftime("%H:%M:%S"), "line and machine:", pf, "" if good else "  <-- scoring_run would refuse to start now", flush=True)
    time.sleep(3)
print("ready" if ok else "NOT ready")
