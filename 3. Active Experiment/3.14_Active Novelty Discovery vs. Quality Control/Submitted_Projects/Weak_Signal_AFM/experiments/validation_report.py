"""Offline verification and paired scoring. No model client is invoked."""

import argparse
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from experiments import validate_hybrid as v
from experiments import validation_baselines as baseline
from experiments.score_review import selective_keep

N_BOOT = 20_000
DATA = (*v.SETS, v.ext.NAME)


def map_error(dataset, run, keep):
    if not np.any(keep):
        return None
    feats, coords = v.features(dataset)
    np.testing.assert_array_equal(coords, run.coords)
    ix = {tuple(site): k for k, site in enumerate(coords)}
    take = [ix[tuple(site)] for site in run.measured[keep]]
    model = v.old.scope.GPModel()
    model.fit(feats[take], run.values[keep])
    pred, _ = model.predict(feats)
    if not np.isfinite(pred).all() or run.truth.std() <= 0:
        raise ValueError("Cannot normalize error")
    return float(np.sqrt(np.mean((pred - run.truth) ** 2)) / run.truth.std())


def audit(row):
    name, seed = row["dataset"], row["seed"]
    job = (name, seed)
    run, log, system, prompt = v.acquire(job)
    v.verify_record(row, v.snapshot(job, run, log, system, prompt))
    discard = v.load_response(row)
    regions = v.old.scope.threshold_sweep.sample()[3] if name == DATA[0] else {}
    rules = run.used.copy()
    keep = selective_keep(rules, run.decisions, discard)
    ref = np.array(run.roles) == "reference"
    eligible = ~ref
    candidate = (np.array(run.decisions) == "novelty") & eligible
    initiator = candidate & (np.array(run.roles) != "neighbour")
    flagged = rules & ~keep
    if (
        np.any(rules & ref)
        or np.any(keep & ~rules)
        or np.any(flagged & ~candidate)
        or np.any(candidate & ~rules)
    ):
        raise ValueError("Filter invariant violated")
    added = np.array([k is not None for _, _, k in log])
    details = []
    in_region = np.zeros(len(log), dtype=bool)
    for i, (r, c, kind) in enumerate(log):
        area = "+".join(k for k, m in regions.items() if m[r, c])
        in_region[i] = bool(area)
        details.append(
            {
                "dataset": name,
                "seed": seed,
                "reading": i + 1,
                "row": r,
                "col": c,
                "role": run.roles[i],
                "injection": kind or "none",
                "region": (area or "outside") if regions else "",
                "eligible": int(eligible[i]),
                "rules_label": run.decisions[i],
                "candidate": int(candidate[i]),
                "initiator": int(initiator[i]),
                "review_flag": int(i + 1 in discard) if row["needs_review"] else "",
                "withheld": int(flagged[i]),
                "rules_used": int(rules[i]),
                "hybrid_used": int(keep[i]),
            }
        )
    base = map_error(name, run, rules)
    if base is not None:
        np.testing.assert_allclose(
            base, run.rmse / run.truth.std(), rtol=1e-8, atol=1e-12
        )
    changed = map_error(name, run, keep) if flagged.any() else base
    rec = {
        "dataset": name,
        "seed": seed,
        "calls": len(log),
        "references": int(ref.sum()),
        "queried": int(row["needs_review"]),
        "quarantined": run.decisions.count("quarantine"),
        "flags": int(flagged.sum()),
        "random_expected": float(
            flagged.sum() * (candidate & added).sum() / candidate.sum()
        )
        if candidate.any()
        else 0.0,
    }
    for label, mask in [("injected", eligible & added), ("clean", eligible & ~added)]:
        rec[label] = int(mask.sum())
        rec["rules_" + label] = int((~rules & mask).sum())
        rec["hybrid_" + label] = int((~keep & mask).sum())
        for key, sub in [("candidate", candidate), ("initiator", initiator)]:
            rec[key + "_" + label] = int((sub & mask).sum())
            rec[key + "_flag_" + label] = int((sub & mask & flagged).sum())
    for key, sub in [
        ("region_clean", eligible & ~added),
        ("rules_region_kept", ~added & rules),
        ("hybrid_region_kept", ~added & keep),
    ]:
        rec[key] = int((sub & in_region).sum()) if regions else ""
    rec["rules_error"] = base
    rec["hybrid_error"] = changed
    return (
        rec,
        details,
        baseline.candidates(details, prompt, name in (DATA[0], DATA[-1])),
    )


def uncertainty(values, denominators, picks):
    # Each draw selects whole scans and both members of each pair together.
    numer = np.asarray(values, float)
    denom = np.asarray(denominators, float)
    den = denom[picks].sum(axis=1)
    ok = den > 0
    if denom.sum() == 0:
        return (None, None, None, 0)
    estimates = numer[picks].sum(axis=1)[ok] / den[ok]
    a, b = np.quantile(estimates, [0.025, 0.975])
    return tuple(round(float(x), 8) for x in (numer.sum() / denom.sum(), a, b)) + (
        int(ok.sum()),
    )


def summary(name, rows):
    rows = [r for r in rows if r["dataset"] == name]

    def col(key):
        return np.array([r[key] for r in rows], dtype=float)

    n = len(rows)
    out = {"dataset": name, "scans": n}
    for k in rows[0]:
        if k in ("dataset", "seed", "rules_error", "hybrid_error"):
            continue
        if rows[0][k] == "":
            out[k] = ""
        elif k == "random_expected":
            out[k] = round(float(col(k).sum()), 6)
        else:
            out[k] = int(col(k).sum())
    for k in (
        "candidate_injected",
        "candidate_clean",
        "candidate_flag_injected",
        "candidate_flag_clean",
        "initiator_injected",
        "initiator_clean",
        "quarantined",
    ):
        out[k + "_scans"] = int((col(k) > 0).sum())
    draws = np.random.default_rng(85000 + DATA.index(name)).integers(
        n, size=(N_BOOT, n)
    )

    def interval(key, values, den):
        for suffix, value in zip(
            ["", "_lo", "_hi", "_valid"], uncertainty(values, den, draws), strict=True
        ):
            out[key + suffix] = value

    for category in ("injected", "clean"):
        interval(
            "flag_rate_" + category,
            col("candidate_flag_" + category),
            col("candidate_" + category),
        )
        interval(
            "extra_rate_" + category, col("candidate_flag_" + category), col(category)
        )
    interval("precision", col("candidate_flag_injected"), col("flags"))
    a, b = col("rules_error"), col("hybrid_error")
    valid = np.isfinite(a) & np.isfinite(b)
    out["empty_pairs"] = int(sum(~valid))
    out["rules_error"] = round(float(a[valid].mean()), 8) if valid.any() else None
    out["hybrid_error"] = round(float(b[valid].mean()), 8) if valid.any() else None
    out["improved"] = int(sum(b[valid] < a[valid]))
    out["worse"] = int(sum(b[valid] > a[valid]))
    out["tied"] = int(sum(b[valid] == a[valid]))
    interval("error_delta", np.where(valid, b - a, 0.0), valid.astype(int))
    return out


def faults(rows, sets):
    for name in sets:
        for fault in v.old.scope.NEW_KINDS:
            sample = [
                x
                for x in rows
                if x["dataset"] == name and x["injection"] == fault and x["eligible"]
            ]
            yield {
                "dataset": name,
                "type": fault,
                "injected": len(sample),
                "rules_excluded": sum(1 - x["rules_used"] for x in sample),
                "candidates": sum(x["candidate"] for x in sample),
                "flagged": sum(x["withheld"] for x in sample),
                "hybrid_excluded": sum(1 - x["hybrid_used"] for x in sample),
            }


def write(path, records, verify=False):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    if verify:
        if path.read_text() != stream.getvalue():
            raise ValueError(f"Cannot reproduce {path}")
    else:
        path.write_text(stream.getvalue())


def report(external, workers, verify):
    folder, _ = v.layout(external)
    locked = v.records(external)
    for row in locked:
        v.load_response(row)
    scans, readings, candidates = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for run, detail, subset in pool.map(audit, locked):
            scans.append(run)
            readings.extend(detail)
            candidates.extend(subset)
    sets = (v.ext.NAME,) if external else v.SETS
    overview = [summary(name, scans) for name in sets]
    comparisons = [
        baseline.compare(name, candidates, name in (DATA[0], DATA[-1])) for name in sets
    ]
    for fname, items in [
        ("baselines", comparisons),
        ("candidates", candidates),
        ("summary", overview),
        ("faults", list(faults(readings, sets))),
        ("scans", scans),
        ("readings", readings),
    ]:
        write(folder / (fname + ".csv"), items, verify)
    for s in overview:
        print(
            s["dataset"],
            s["scans"],
            "scans, flagged",
            f"{s['candidate_flag_injected']}/{s['candidate_injected']} injected,",
            f"{s['candidate_flag_clean']}/{s['candidate_clean']} clean,",
            "error delta",
            s["error_delta"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external",
        action="store_true",
        help="score only the Ræder dataset, using RAEDER_ZIP",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare existing tables instead of overwriting",
    )
    args = parser.parse_args()
    report(args.external, args.workers, args.verify)
