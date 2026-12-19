"""Summarize option_a/results/heldout_option_a.csv: pass rate, mean score and time per part and task."""
import csv, os
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "heldout_option_a.csv"))))
for part in dict.fromkeys(r["part"] for r in rows):
    for task in ("S1-a", "S1-b", "S1-c", "all"):
        x = [r for r in rows if r["part"] == part and task in (r["task"], "all")]
        print("%-13s %-4s %4d/%-4d  score %.3f  time %.2f s  worst d50/target %.2f  min CNR %.1f" % (
            part, task, sum(int(r["passed"]) for r in x), len(x), sum(float(r["score"]) for r in x) / len(x),
            sum(float(r["time_s"]) for r in x) / len(x), max(float(r["d50_over_target"]) for r in x),
            min(float(r["cnr"]) for r in x)))
