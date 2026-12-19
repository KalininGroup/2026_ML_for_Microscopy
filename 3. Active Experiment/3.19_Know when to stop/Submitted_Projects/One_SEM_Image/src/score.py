"""Score immutable replay decisions against the held-out specimen labels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from common import DATA, PAPER, SAMPLES, STARTER, dump, read_json, require, sha, table
from controller import CAPS, FIXED, TOLERANCE
from field_replay import CFG, PLANS, PREDICTIONS, fold_id
from integrity import check_frames, references, verify_identity
from measure import SIDE, expand
from placement import evaluate

sys.path.insert(0, str(STARTER / "src"))
from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, iou

Row = dict[str, Any]
RESULTS = PAPER / "study/results-v2"
METRICS = (
    "coverage",
    "mae_pp",
    "iou",
    "wrong_stop_fraction_of_all",
    "wrong_stop_fraction_of_accepted",
    "cost_proxy",
)


def masks(path: Path) -> dict[str, np.ndarray]:
    """Recover every mask and reject an altered or duplicate table entry."""
    output = {}
    with np.load(path, allow_pickle=False) as saved:
        for code, packed in zip(saved["keys"].tolist(), saved["bits"], strict=True):
            require(
                code == hashlib.sha256(packed.tobytes()).hexdigest() and code not in output,
                "Bad mask key",
            )
            output[code] = np.unpackbits(packed).reshape(SIDE, SIDE).astype(bool)
    return output


def flatten(records: list[Row], summary: dict[str, Any]) -> list[Row]:
    """Include explicit counts beside each condition and each macro score."""
    out = []
    for policy, macro in summary.items():
        for row in [*macro["per_specimen"], macro]:
            specimen = row.get("specimen", "macro")
            chosen = [
                r
                for r in records
                if r["policy"] == policy and (specimen == "macro" or r["specimen"] == specimen)
            ]
            current = [r for r in chosen if r["accepted"]]
            wrong = sum(r["error_pp"] > TOLERANCE for r in current)
            out.append(
                {
                    "policy": policy,
                    "specimen": specimen,
                    "regions": len(chosen),
                    "accepted": len(current),
                    "wrong": wrong,
                    "nonempty_specimens": len({r["specimen"] for r in current}),
                    **{k: row[k] for k in METRICS},
                    "mean_us": row["cost_proxy"] / 1024**2,
                    "simultaneous_us": fmean(r["simultaneous_us"] for r in chosen),
                }
            )
    return out


def stress_table(rows: list[Row]) -> list[Row]:
    """Give each region equal weight by reducing repeated conditions before specimens."""
    out = []
    for policy in sorted({r["policy"] for r in rows}):
        region = []
        for roi in sorted({r["roi"] for r in rows}):
            chosen = [r for r in rows if r["policy"] == policy and r["roi"] == roi]
            require(
                len(chosen) > 0 and len({r["case"] for r in chosen}) == len(chosen),
                "Incomplete stress group",
            )
            summary = summarize(chosen, TOLERANCE)[policy]
            region.append(
                {
                    "policy": policy,
                    "specimen": chosen[0]["specimen"],
                    "roi": roi,
                    "episodes": len(chosen),
                    **{k: summary[k] for k in METRICS},
                }
            )
        out.extend(region)
        aggregated: list[Row] = []
        for name in [*SAMPLES, "macro"]:
            block = (
                aggregated.copy()
                if name == "macro"
                else [entry for entry in region if entry["specimen"] == name]
            )
            require(len(block) == (3 if name == "macro" else 4), "Stress hierarchy")
            values = {}
            for metric in METRICS:
                defined = [r[metric] for r in block if r[metric] is not None]
                values[metric] = fmean(defined) if defined else None
            aggregated.append(
                {
                    "policy": policy,
                    "specimen": name,
                    "roi": "aggregate",
                    "episodes": sum(r["episodes"] for r in block),
                    **values,
                }
            )
        out.extend(aggregated)
    return out


def unpack(
    plan: Path, data: Path, *, arm: str, pool: str, gate: str, cache: Path = PREDICTIONS
) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """Evaluate every immutable mask, accounting for abstentions and real exposure charges."""
    dataset = Dataset(data / "starter")
    official = {e["roi"]: e for e in dataset.regions}
    manifest = read_json(plan / "manifest.json")
    verify_identity(manifest, arm, pool, gate, cache)
    certified = references(data, dataset)
    check_frames(cache, dataset, arm, pool)
    require(manifest["schema"] == "decisions-v1", "Unexpected decision format")
    others = (
        {e["identifier"]: e for e in read_json(data / "episodes.json") if not e["standard"]}
        if manifest["extended"]
        else {}
    )
    records = []
    traces = []
    placements = []
    stress = []
    for specimen in SAMPLES:
        group = fold_id(set(SAMPLES) - {specimen})
        root = plan / f"train{group}"
        decisions = read_json(root / "decisions.json")
        maps = masks(root / "masks.npz")
        require(set(maps) == {r["mask"] for r in decisions}, "Mask inventory")
        labels = {roi: certified[roi] for roi, e in official.items() if e["specimen"] == specimen}
        overlaps: dict[tuple[str, str], float] = {}
        for r in decisions:
            roi = r["roi"]
            case = r["case"]
            e = official[case] if case == roi else others[case]
            require(
                roi in labels and e["roi"] == roi and specimen == e["specimen"] == r["specimen"],
                "Incorrect test fold",
            )
            prediction = maps[r["mask"]]
            truth = labels[roi]
            require(
                prediction.mean() == r["prediction_fraction"],
                "Reported fraction inconsistent with mask",
            )
            key = (roi, r["mask"])
            if key not in overlaps:
                overlaps[key] = iou(expand(prediction), truth)
            ref = float(truth.mean())
            signed = 100.0 * (r["prediction_fraction"] - ref)
            steps = r["steps"]
            require(
                [s["view"] for s in steps] == r["requested"]
                and len(set(r["requested"])) == len(steps),
                "Malformed trace",
            )
            bill = 0.0
            paired: dict[str, float] = {}
            for step in steps:
                view = step["view"]
                cost = e["views"][view]["dwell_s"] * 1e6
                level = view.split("_")[1]
                paired[level] = max(paired.get(level, 0.0), cost)
                bill += cost * 1024**2
                require(
                    math.isclose(step["cost_proxy"], bill, abs_tol=1e-8), "Trace cost mismatch"
                )
            require(bill == r["cost_proxy"], "Incorrect bill")
            name = r["policy"]
            if name == "select":
                name = f"select_{r['incremental_cap']:g}"
            record = {
                "held_out_specimen": specimen,
                "specimen": specimen,
                "roi": roi,
                "case": case,
                "policy": name,
                "prediction_fraction": r["prediction_fraction"],
                "reference_fraction": ref,
                "signed_error_pp": signed,
                "error_pp": abs(signed),
                "iou": overlaps[key],
                "accepted": r["accepted"],
                "cost_proxy": r["cost_proxy"],
                "requested": ";".join(r["requested"]),
                "low_risk_score_pp": steps[0].get("risk_pp"),
                "risk_pp": r["risk_pp"],
                "selected": r["selected"],
                "initial_us": steps[0]["cost_proxy"] / 1024**2,
                "simultaneous_us": sum(paired.values()),
                "incremental_cap": r["incremental_cap"],
                "assignment": r["assignment"],
                "mask": r["mask"],
            }
            if name == "placed":
                placements.append(record)
            elif case != roi:
                stress.append(record)
                if name.startswith("select_"):
                    stress.append(
                        {**record, "accepted": True, "policy": name.replace("select", "forced")}
                    )
            else:
                records.append(record)
                for j, step in enumerate(steps, 1):
                    traces.append(
                        {
                            "specimen": specimen,
                            "roi": roi,
                            "policy": name,
                            "step": j,
                            **{
                                k: step.get(k)
                                for k in (
                                    "view",
                                    "fraction",
                                    "soft",
                                    "sd_pp",
                                    "entropy",
                                    "contrast",
                                    "sensitivity_pp",
                                    "risk_pp",
                                    "selected",
                                    "action",
                                    "reason",
                                    "cost_proxy",
                                    "remaining_us",
                                )
                            },
                        }
                    )
                if name.startswith("select_"):
                    records.append(
                        {**record, "accepted": True, "policy": name.replace("select", "forced")}
                    )
    lookup = {
        (r["roi"], r["incremental_cap"]): r["low_risk_score_pp"]
        for r in records
        if r["policy"].startswith("select_")
    }
    for row in placements:
        row["low_risk_score_pp"] = lookup[row["roi"], row["incremental_cap"]]
    require(
        len(records)
        == len({(r["roi"], r["policy"]) for r in records})
        == 12 * (len(FIXED) + 2 * len(CAPS)),
        "Incomplete policy results",
    )
    if manifest["extended"]:
        require(len(stress) == 121 * 9, "Missing stress episode")
    return records, traces, placements, stress


def run(
    plan: Path,
    data: Path,
    output: Path,
    *,
    arm: str,
    pool: str,
    gate: str,
    cache: Path = PREDICTIONS,
) -> None:
    """Save comparable official metrics and separate matched and extension diagnostics."""
    results, traces, placements, stress = unpack(
        plan, data, arm=arm, pool=pool, gate=gate, cache=cache
    )
    summary = summarize(results, TOLERANCE)
    scores, distributions, bounds = evaluate(placements)
    output.mkdir(exist_ok=False, parents=True)
    table(output / "roi_results.csv", results)
    table(output / "decision_trace.csv", traces)
    table(output / "metrics.csv", flatten(results, summary))
    table(output / "placements.csv", placements)
    table(output / "assignment_scores.csv", scores)
    table(output / "matched.csv", distributions)
    table(output / "reference_sensitivity.csv", bounds)
    if stress:
        table(output / "stress_cases.csv", stress)
        table(output / "stress.csv", stress_table(stress))
    dump(
        output / "summary.json",
        {
            "synthetic_demo": False,
            "tolerance_pp": TOLERANCE,
            "policies": summary,
            "sensitivity": {f"{t:g}": summarize(results, t) for t in (1.0, 2.0, 3.0)},
            "cost_units": "microseconds per pixel times registered pixels. Proxy only.",
        },
    )
    dump(
        output / "manifest.json",
        {
            "decisions": sha(plan / "manifest.json"),
            "arm": arm,
            "pool": pool,
            "gate": gate,
            "outputs": {f.name: sha(f) for f in output.iterdir()},
        },
    )
    print(
        output.name,
        len(results),
        "standard rows",
        len(placements),
        "assignment rows",
        len(stress),
        "stress rows",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--plans", type=Path, default=PLANS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--arms", nargs="+", default=CFG["arms"], choices=CFG["arms"])
    parser.add_argument("--pools", nargs="+", default=CFG["pools"], choices=CFG["pools"])
    parser.add_argument("--gate", choices=("gain", "subset"), default="gain")
    parser.add_argument("--cache", type=Path, default=PREDICTIONS)
    args = parser.parse_args()
    for arm, pool in itertools.product(args.arms, args.pools):
        run(
            args.plans / f"{arm}-{pool}",
            args.data,
            args.out / f"{arm}-{pool}",
            arm=arm,
            pool=pool,
            gate=args.gate,
            cache=args.cache,
        )
