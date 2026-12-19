"""Live progress of a bench, an evaluator test or a factory run, read from runs/events.jsonl (no twin, no LLM).

    python3 bench_progress.py [RUN_ID] [--seeds 10] [--every 10]

Without RUN_ID: the run of the most recent event (works for `skillfactory bench`, `skillfactory.evaluator` and
`skillfactory run`). --seeds: seeds expected per task (for the time left). --every N: refresh every N s (Ctrl-C)."""
import argparse
import json
import time
from pathlib import Path

EVENTS = Path(__file__).resolve().parent / "runs" / "events.jsonl"


def last_run():
    with open(EVENTS, "rb") as f:                            # read the tail only: the file is large
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 200_000))
        lines = f.read().decode(errors="ignore").splitlines()[1:]
    for l in reversed(lines):
        try:
            return json.loads(l)["run"]
        except (ValueError, KeyError):
            continue
    return None


def show(run, n):
    ev = []
    with open(EVENTS) as f:
        for l in f:
            if run in l:
                try:
                    ev.append(json.loads(l))
                except ValueError:
                    pass
    if not ev:
        print("no event for run %s" % run)
        return
    t0, now = ev[0]["ts"], time.time()
    tasks, order = {}, []
    for e in ev:
        t = e.get("task") or "test"
        k = e["kind"]
        if k in ("prepare", "check", "report") and t not in tasks:
            tasks[t] = {"prep": [], "checks": [], "report": None}
            order.append(t)
        if k == "prepare":
            tasks[t]["prep"].append((e["ts"], e.get("seed")))
        elif k == "check":
            tasks[t]["checks"].append(e)
        elif k == "report":
            tasks[t]["report"] = e
    ended = any(e["kind"] == "run_end" for e in ev)
    idle = now - ev[-1]["ts"]
    state = "ENDED" if ended else ("no event for %.0f s (finished or stalled)" % idle if idle > 60 else "running")
    print("%s  run %s, %.0f s since start, %s" % (time.strftime("%H:%M:%S"), run, now - t0, state))
    for t in order:
        d = tasks[t]
        ok = sum(1 for c in d["checks"] if c.get("ok"))
        line = "  %-20s %d/%d seeds done, %d ok" % (t, len(d["checks"]), n, ok)
        if d["report"]:
            r = d["report"]
            line += " | DONE: %.0f%% success, %.1f s/seed, score %.3f" % (100 * r["success_rate"], r["mean_seconds"],
                                                                         r["score"])
        elif d["prep"] and len(d["checks"]) < len(d["prep"]):
            ts, seed = d["prep"][-1]
            p = [x[0] for x in d["prep"]]
            per = (p[-1] - p[0]) / (len(p) - 1) if len(p) > 1 else None
            line += " | seed %s running %.0f s" % (seed, now - ts)
            if per:
                line += ", ~%.0f s/seed, ~%.0f s left" % (per, max(0.0, per * (n - len(p)) + per - (now - ts)))
        print(line)
        for c in d["checks"]:
            print("      seed %-6s %s  %5.1f s" % (c.get("seed"), "OK  " if c.get("ok") else "FAIL", c.get("seconds", 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--every", type=float, default=0)
    a = ap.parse_args()
    while True:
        run = a.run or last_run()
        show(run, a.seeds)
        if not a.every:
            break
        time.sleep(a.every)
        print()


if __name__ == "__main__":
    main()
