"""E23, added after the result was seen (descriptive): the rule against always fast and always slow, over all 20 trios.

    .venv/Scripts/python.exe scripts/e23_averages.py    # CPU; reads results/e23_fresh_models/fractions.csv

For every trio of the six starter-only models per fold (seeds 0 to 5), limit 2.5 points: how many of the fields are
more than 5 points off when the fast scan is always taken, when the slow scan is always taken (fused), and among the
answers of the rule; and how many of the bad fast readings the rule accepted straight from the fast scan.
Writes results/e23_fresh_models/averages.csv and averages.md.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "e23_fresh_models"
TAU, TOL = 2.5, 5.0
NAMES = {"main": "12 held-out fields", "other": "35 fast scans, other microscopes"}


def per_trio(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in f.groupby("set"):
        ref = 100 * g["reference_fraction"].to_numpy()
        for trio in combinations(range(6), 3):
            fast = 100 * g[[f"fast_fraction_seed{s}" for s in trio]].to_numpy()
            slow = 100 * g[[f"fused_fraction_seed{s}" for s in trio]].to_numpy()
            e_fast, e_slow = abs(fast.mean(1) - ref), abs(slow.mean(1) - ref)
            ok_fast, ok_slow = np.ptp(fast, axis=1) <= TAU, np.ptp(slow, axis=1) <= TAU
            answered, err = ok_fast | ok_slow, np.where(ok_fast, e_fast, e_slow)
            cost = (g["cost_fast"] + np.where(ok_fast, 0, g["cost_slow"])).sum() / g["cost_fast"].sum()
            rows.append({"set": name, "trio": "-".join(map(str, trio)), "n": len(g),
                         "always_fast_wrong": int((e_fast > TOL).sum()), "always_slow_wrong": int((e_slow > TOL).sum()),
                         "rule_answered": int(answered.sum()), "rule_wrong": int((answered & (err > TOL)).sum()),
                         "bad_fast_accepted_as_is": int((ok_fast & (e_fast > TOL)).sum()),
                         "largest_accepted_pp": float(err[answered].max()), "rule_beam": float(cost)})
    return pd.DataFrame(rows)


def main() -> None:
    f = pd.read_csv(OUT / "fractions.csv")
    r = per_trio(f)
    r.to_csv(OUT / "averages.csv", index=False)
    md = ["# E23: the rule against always fast and always slow, mean over the 20 trios", "",
          "Added after the E23 result was seen; descriptive. The trios share models and fields, so this is a mean, not a "
          "test. Limit 2.5 points; wrong = more than 5 points off. Made by `scripts/e23_averages.py`.", "",
          "| Set | Always fast: wrong | Always slow: wrong | Rule: wrong answers | Rule: answered | Rule: beam (x fast) | "
          "Bad fast scans the rule did not accept as they were | Largest accepted error over all trios (points) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, g in r.groupby("set"):
        bad, missed = g["always_fast_wrong"].sum(), g["bad_fast_accepted_as_is"].sum()
        md.append(f"| {NAMES[name]} | {g['always_fast_wrong'].mean():.2f} | {g['always_slow_wrong'].mean():.2f} | "
                  f"{g['rule_wrong'].mean():.2f} | {g['rule_answered'].mean():.1f} of {g['n'].iloc[0]} | "
                  f"{g['rule_beam'].mean():.2f} | {bad - missed} of {bad} ({100 * (bad - missed) / bad:.0f} %) | "
                  f"{g['largest_accepted_pp'].max():.1f} |")
    (OUT / "averages.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:]))
    print(r[(r.set == "other")].sort_values("largest_accepted_pp").tail(6).to_string())


if __name__ == "__main__":
    main()
