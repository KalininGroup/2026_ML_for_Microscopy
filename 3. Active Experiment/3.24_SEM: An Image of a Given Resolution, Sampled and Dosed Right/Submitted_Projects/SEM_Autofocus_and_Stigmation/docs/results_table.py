"""Print the README results table from the saved per-run CSVs (no simulation).

    python docs/results_table.py

Per task and profile, held-out seeds 70-199: pass count with the 95 % Wilson lower bound, mean score with a
95 % bootstrap interval over seeds (2000 resamples, seed 0, as in `sem_s1.report per_task`), mean simulated
time, mean images per run, worst d50/target, worst CNR, probe current range. Then the same over all three tasks,
and the baseline analytical_rose on its tuning seeds 0-49.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sem_s1.report import HELD_OUT, TARGET_NM, load, stats   # noqa: E402


def boot(rows, n=2000):
    seeds = sorted({r["seed"] for r in rows})
    by = {s: [r["score"] for r in rows if r["seed"] == s] for s in seeds}
    rng = np.random.default_rng(0)
    b = [np.mean(sum((by[s] for s in rng.choice(seeds, len(seeds))), [])) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def line(label, task, rows):
    s = stats(rows)
    lo, hi = boot(rows)
    cur = [r["current_nA"] for r in rows if r["current_nA"] is not None]
    seeds = sorted({r["seed"] for r in rows})
    print("| %s | %s | %d-%d | %d/%d (≥ %.1f %%) | %.5f (%.5f-%.5f) | %.3f s | %.2f | %.3f | %.2f | %.2f-%.2f |" % (
        label, task, seeds[0], seeds[-1], s["passed"], s["n"], 100 * s["ci"][0], s["score"], lo, hi, s["time"],
        s["frames"], s["worst_res"], s["worst_cnr"], min(cur), max(cur)))


def main():
    print("| Profile | Task | Seeds | Passed (95 % lower bound) | Mean score (95 % interval) | Mean time | Images "
          "| Worst d50/target | Worst CNR | Probe current (nA) |")
    print("|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|")
    for name, label in (("rose_adaptive_twin", "A"), ("rose_adaptive_real", "B")):
        rows = [r for r in load(ROOT / "results" / (name + ".csv")) if r["seed"] >= HELD_OUT]
        for t in TARGET_NM:
            line(label, t, [r for r in rows if r["task"] == t])
        line(label, "all", rows)
    base = load(ROOT / "results" / "analytical_rose.csv")
    for t in TARGET_NM:
        line("baseline", t, [r for r in base if r["task"] == t])
    line("baseline", "all", base)


if __name__ == "__main__":
    main()
