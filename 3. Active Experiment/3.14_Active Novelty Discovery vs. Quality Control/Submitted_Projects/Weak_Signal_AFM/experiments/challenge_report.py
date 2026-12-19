"""Score only the preselected cases and the unmodified controls. No API access."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from math import sqrt
from pathlib import Path
from statistics import NormalDist, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import validation_challenge as study
from experiments.score_review import selective_keep
from experiments.validation_report import write

METHODS = ("reviewer", "drop", "ramp")


def wilson(successes, total):
    if not total:
        return None, None
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    center = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    width = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / (1 + z**2 / total)
    return round(max(0.0, center - width), 6), round(min(1.0, center + width), 6)


def score(row):
    job = (row["dataset"], row["seed"], row["arm"])
    match, prompt, run, log = study.simulate(job)
    study.v.verify_record(row, match)
    marked = study.v.load_response(row)
    withheld = run.used & ~selective_keep(run.used, run.decisions, marked)
    out = {key: row[key] for key in ("dataset", "arm", "seed")}
    details = []
    for i, (line, decision, (r, c, kind)) in enumerate(
        zip(prompt.splitlines()[-row["n"] :], run.decisions, log, strict=True), 1
    ):
        if decision != "novelty":
            continue
        parts = line.split()
        if list(map(int, parts[:3])) != [i, r, c] or len(parts) != 132:
            raise ValueError("Measurement order mismatch")
        changes = [b - a for a, b in pairwise(map(int, parts[4:]))]
        details.append(
            {
                **out,
                "reading": i,
                "row": r,
                "col": c,
                "role": run.roles[i - 1],
                "injection": kind or "none",
                "drop_score": -min(changes),
                "ramp_score": median(changes),
                "reviewer": int(withheld[i - 1]),
            }
        )
    budget = int(withheld.sum())
    for method in METHODS[1:]:
        for index, d in enumerate(
            sorted(details, key=lambda r: (-r[method + "_score"], r["reading"]))
        ):
            d[method] = int(index < budget)
    out.update(
        calls=row["n"],
        queried=int(row["needs_review"]),
        candidates=len(details),
        leaks=row["leaks"],
        flags=budget,
    )
    if (
        sum(r["injection"] == "leak" for r in details) != row["leaks"]
        or bool(details) != row["needs_review"]
    ):
        raise ValueError("Candidate count mismatch")
    for method in METHODS:
        chosen = [d for d in details if d[method]]
        if len(chosen) != budget:
            raise ValueError("Budget mismatch")
        out[method + "_leak"] = sum(d["injection"] == "leak" for d in chosen)
        out[method + "_other"] = sum(
            d["injection"] not in ("none", "leak") for d in chosen
        )
        out[method + "_clean"] = sum(d["injection"] == "none" for d in chosen)
    return out, details


def summarize(name, arm, scans):
    rows = [s for s in scans if s["dataset"] == name and s["arm"] == arm]
    n = len(rows)
    out = {"dataset": name, "arm": arm, "scans": n}
    for k in rows[0]:
        if k not in ("dataset", "arm", "seed"):
            out[k] = sum(r[k] for r in rows)
    out["flagged_scans"] = sum(r["flags"] > 0 for r in rows)
    for method in METHODS:
        out[method + "_leak_scans"] = sum(r[method + "_leak"] > 0 for r in rows)
        if method != "reviewer":
            out["only_reviewer_vs_" + method] = sum(
                r["reviewer_leak"] > 0 and r[method + "_leak"] == 0 for r in rows
            )
            out["only_" + method + "_vs_reviewer"] = sum(
                r["reviewer_leak"] == 0 and r[method + "_leak"] > 0 for r in rows
            )
    out["endpoint"] = "leak_scans" if arm == "leak" else "flagged_scans"
    out["successes"] = (
        out["reviewer_leak_scans"] if arm == "leak" else out["flagged_scans"]
    )
    out["lo"], out["hi"] = wilson(out["successes"], n)
    return out


def report(workers, verify):
    rows = study.records()
    for row in rows:
        study.v.load_response(row)
    scans, candidates = [], []
    with ProcessPoolExecutor(workers) as pool:
        for scan, details in pool.map(score, rows):
            scans.append(scan)
            candidates.extend(details)
    overall = [
        summarize(name, arm, scans)
        for arm in ("leak", "control")
        for name in study.NAMES
    ]
    for filename, values in [
        ("summary", overall),
        ("scans", scans),
        ("candidates", candidates),
    ]:
        write(study.OUT / (filename + ".csv"), values, verify)
    for s in overall:
        print(s["dataset"], s["arm"], s["endpoint"], s["successes"], "/", s["scans"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report(args.workers, args.verify)
