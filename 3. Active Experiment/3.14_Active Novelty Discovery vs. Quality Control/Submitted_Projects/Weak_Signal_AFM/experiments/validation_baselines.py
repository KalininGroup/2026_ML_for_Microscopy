"""Selection at an equal review budget. See validation/baselines.md."""

import itertools
from collections import defaultdict
from math import comb, isclose


def hit_distribution(total, positives, flags):
    """Exact random draw without replacement, indexed by number of injected hits."""
    return [
        comb(positives, k) * comb(total - positives, flags - k) / comb(total, flags)
        for k in range(flags + 1)
    ]


def random_comparison(groups, observed):
    dist = [1.0]
    for records in groups:
        flagged = sum(r["reviewed"] for r in records)
        n = sum(r["injected"] for r in records)
        probs = hit_distribution(len(records), n, flagged)
        new = [0.0] * (len(dist) + flagged)
        for i, a in enumerate(dist):
            for j, b in enumerate(probs):
                new[i + j] += a * b
        dist = new
    if not isclose(sum(dist), 1.0):
        raise ValueError("Probability mass changed")
    return sum(k * p for k, p in enumerate(dist)), sum(dist[observed:])


def candidates(details, prompt, cafm):
    # Label and flag columns are held back from the ranking function below.
    lines = prompt.splitlines()[-len(details) :]
    result = []
    for r, line in zip(details, lines, strict=True):
        if not r["candidate"]:
            continue
        parts = line.split()
        if [int(x) for x in parts[:3]] != [r["reading"], r["row"], r["col"]]:
            raise ValueError("Curve order changed")
        samples = list(map(int, parts[4:]))
        score = max(x - y for x, y in itertools.pairwise(samples)) if cafm else ""
        result.append(
            {
                "dataset": r["dataset"],
                "seed": r["seed"],
                "reading": r["reading"],
                "injected": int(r["injection"] != "none"),
                "reviewed": r["withheld"],
                "largest_drop": score,
                "by_scan": "",
                "by_recording": "",
            }
        )
    return result


def rank(rows, budget, key):
    def order(r):
        return -r["largest_drop"], r["seed"], r["reading"]

    for i, r in enumerate(sorted(rows, key=order)):
        r[key] = int(i < budget)


def compare(name, rows, cafm):
    rows = [r for r in rows if r["dataset"] == name]
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"]].append(r)
    flags = sum(r["reviewed"] for r in rows)
    hits = sum(r["injected"] * r["reviewed"] for r in rows)
    mean, tail = random_comparison(groups.values(), hits)
    result = {
        "dataset": name,
        "candidates": len(rows),
        "injected": sum(r["injected"] for r in rows),
        "flags": flags,
        "reviewer_hits": hits,
        "random_expected": round(mean, 6),
        "random_tail": f"{tail:.9g}",
    }
    if cafm:
        for batch in groups.values():
            rank(batch, sum(r["reviewed"] for r in batch), "by_scan")
        rank(rows, flags, "by_recording")
    for k in ("by_scan", "by_recording"):
        result[k + "_hits"] = sum(r["injected"] * r[k] for r in rows) if cafm else ""
        result[k + "_shared_hits"] = (
            sum(r["injected"] * r[k] * r["reviewed"] for r in rows) if cafm else ""
        )
    return result
