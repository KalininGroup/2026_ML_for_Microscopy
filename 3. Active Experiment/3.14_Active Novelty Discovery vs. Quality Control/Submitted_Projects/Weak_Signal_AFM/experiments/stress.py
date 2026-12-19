"""Sensitivity to weaker losses, smaller patches and noisier reference sites.
New random starts, unchanged policy. No repeated control rows across losses.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import count
from same_reading import setup, trial


def study(seed):
    rows = []
    for gain in (0.1, 0.35, 0.7):
        for r in trial(
            (seed, "random"), gain=gain, jitter=0.12, radius=2, modes=("adaptive",)
        ):
            if r["cause"] == "control" and gain != 0.1:
                continue
            rows.append({"gain": 1.0 if r["cause"] == "control" else gain, **r})
    return rows


if __name__ == "__main__":
    starts = []
    for seed in count(42000):
        if setup(seed, "random") is not None:
            starts.append(seed)
        if len(starts) == 100:
            break
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for group in pool.map(study, starts) for r in group]
    with Path(__file__).with_suffix(".csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Last seed", starts[-1])
    for key in dict.fromkeys((r["gain"], r["cause"]) for r in rows):
        part = [r for r in rows if (r["gain"], r["cause"]) == key]
        print(
            key,
            "warnings, stops, flags, rejected",
            sum(bool(r["warning"]) for r in part),
            sum(bool(r["stop"]) for r in part),
            sum(r["final_decision"] == "novelty" for r in part),
            sum(r["final_decision"] == "artifact" for r in part),
        )
