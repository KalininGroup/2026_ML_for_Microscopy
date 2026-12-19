"""Per-task history of factory runs, from runs/events.jsonl (no LLM, no twin): one row per run, for the analyst.

    python history.py tem_autofocus > runs/history_tem_autofocus.md"""
import json, sys, time
from pathlib import Path
task = sys.argv[1]
runs = {}
for l in open(Path(__file__).resolve().parent / "runs" / "events.jsonl"):
    if task not in l:
        continue
    try:
        e = json.loads(l)
    except ValueError:
        continue
    if e.get("task") != task or not e.get("run"):
        continue
    r = runs.setdefault(e["run"], {"t0": e["ts"], "t1": e["ts"], "best": None, "its": set(), "end": "", "start": ""})
    r["t1"] = e["ts"]
    k, st = e.get("kind"), str(e.get("stage", ""))
    if k == "start_from":
        r["start"] = "start-from (%s lines)" % e.get("lines")
    if k == "report" and st in ("smoke", "train", "val", "holdout") and not e.get("fatal"):
        r["its"].add(e.get("it"))
        if st in ("smoke", "train"):
            c = (st == "train", e.get("success_rate", 0), e.get("score", 0), e.get("it"), len(e.get("seeds") or []))
            if r["best"] is None or c[:3] > r["best"][:3]:
                r["best"] = c
        else:
            r["end"] += "%s %.0f%% (score %.3f) " % (st, 100 * e.get("success_rate", 0), e.get("score", 0))
    if k in ("frozen", "give_up", "val_failed", "vs_reference"):
        r["end"] += k + " "
print("# History of factory runs: %s (generated %s from runs/events.jsonl)\n" % (task, time.strftime("%d %b %H:%M")))
print("Runs shorter than 2 min (15 Dec demos on the fake twin) are left out. 15 Dec runs used the bare bench (no chain\nstart): their scores are not comparable with the chained bench of 16-17 Dec.\n")
print("| Run | Date | Duration | Iterations evaluated | Start | Best (stage, success, score, it, seeds) | End |")
print("|---|---|---|---|---|---|---|")
for run, r in sorted(runs.items(), key=lambda x: x[1]["t0"]):
    if not r["its"] or r["t1"] - r["t0"] < 120:          # < 2 min: demo / fake-twin runs of 15 Dec
        continue
    b = r["best"]
    best = "%s %.0f%% %.3f it%s (%d seeds)" % ("train" if b[0] else "smoke", 100 * b[1], b[2], b[3], b[4]) if b else "-"
    print("| %s | %s | %.0f min | %d | %s | %s | %s |" % (run, time.strftime("%d/%m %H:%M", time.localtime(r["t0"])),
          (r["t1"] - r["t0"]) / 60, len(r["its"]), r["start"] or "LLM draft", best, r["end"].strip() or "stopped / budget"))
