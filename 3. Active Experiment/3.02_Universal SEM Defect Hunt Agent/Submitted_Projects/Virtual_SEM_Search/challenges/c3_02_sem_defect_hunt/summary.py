"""Success rate per practice task from outputs/3.2/results.jsonl:  python summary.py test1 [test2 ...]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

rows = defaultdict(list)
for line in open(Path(__file__).resolve().parents[2] / "outputs/3.2/results.jsonl"):
    r = json.loads(line)
    if r["tag"] in sys.argv[1:]:
        rows[r["task"][5:]].append(r)
print("| Task | Correct, new samples | Simulated time | Actions | Wall-clock time | Failures |\n|---|---|---|---|---|---|")
for t, R in rows.items():
    mean = lambda k: sum(r.get(k) or 0 for r in R) / len(R)
    bad = "; ".join(sorted({r["reason"] for r in R if not r["correct"]}))
    print(f"| {t} | {sum(r['correct'] for r in R)} of {len(R)} | {mean('sim'):.0f} s | {mean('actions'):.0f} | {mean('wall'):.0f} s | {bad} |")
