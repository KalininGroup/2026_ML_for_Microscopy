"""Exchange marginal detector purchases between equal-priced settings of the same field."""

from __future__ import annotations

import argparse
import hashlib
import itertools
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import scale_guard as sg
import scale_se_bank as bank
import scale_sentinel_score as base
import scale_slot_data as sd
from common import DATA, SAMPLES, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from integrity import references
from scale_single_score import average
from scale_slot_score import check_bill, mask_metrics
from scale_square import Ledger

Row = dict[str, Any]
Lookup = dict[tuple[str, str], Row]

DEFAULT = base.ROOT / "sentinel-cross"


def hist(options: list[list[int]]) -> dict[int, int]:
    """Convolve the equally likely paired choices, retaining ties and immovable pairs."""
    dist = Counter({0: 1})
    for alternatives in options:
        require(bool(alternatives), "No assignments")
        new: Counter[int] = Counter()
        for m, n in dist.items():
            for a in alternatives:
                new[m + a] += n
        dist = new
    return dict(sorted(dist.items()))


def support(a: Row, b: Row, *, fixed: bool) -> list[tuple[int, int]]:
    """An extra slot can change sides if neither decision is fixed by the endpoint rule."""
    actual = (int(a["purchased"]), int(b["purchased"]))
    restricted = fixed and any(r["reason"] in ("empty", "full") for r in (a, b))
    return [actual] if sum(actual) != 1 or restricted else [(1, 0), (0, 1)]


def compare(
    pairing: list[tuple[Row, Row]], idx: Lookup, *, fixed: bool
) -> tuple[Row, dict[int, int]]:
    """Hold each field's invoice constant while changing which setting receives SE."""
    costs = []
    bought5 = bought20 = movable = sent5 = 0
    data = []
    for a, b in pairing:
        x, y = a["identifier"], b["identifier"]
        first, second = idx[x, "sentinel"], idx[y, "sentinel"]
        require(
            a["roi"] == b["roi"]
            and a["sem"] == b["sem"]
            and all(sd.price(a, k) == sd.price(b, k) for k in ("both", "low")),
            "Different condition support",
        )
        choices = support(first, second, fixed=fixed)
        observed = int(first["purchased"]), int(second["purchased"])
        bought5 += observed[0]
        bought20 += observed[1]
        movable += int(len(choices) == 2)
        sent5 += int(len(choices) == 2) * observed[0]
        outcomes = {}
        for choice in choices:
            lo, hi = (
                idx[k, "always" if buy else "first"] for k, buy in zip((x, y), choice, strict=True)
            )
            require(
                Decimal(lo["paid_us"]) + Decimal(hi["paid_us"])
                == Decimal(first["paid_us"]) + Decimal(second["paid_us"]),
                "Invoice change",
            )
            outcomes[choice] = (
                int(lo["miss"]) + int(hi["miss"]),
                (float(lo["error"]) + float(hi["error"])) / 2,
            )
        costs.append([m for m, _ in outcomes.values()])
        row = {"roi": a["roi"]}
        for key, k in (("observed", observed), ("low", choices[0]), ("high", choices[-1])):
            row[key + "_miss"], row[key + "_mae"] = outcomes[k]
        row["uniform_miss"] = fmean(costs[-1])
        row["uniform_mae"] = fmean(v for _, v in outcomes.values())
        data.append(row)
    freq = hist(costs)
    actual = sum(r["observed_miss"] for r in data)
    require(sum(freq.values()) == 2**movable and actual in freq, "Assignment count drift")
    return {
        "pairs": len(pairing),
        "bought5": bought5,
        "bought20": bought20,
        "movable": movable,
        "movable_low": sent5,
        "placements": sum(freq.values()),
        "as_good": sum(n for v, n in freq.items() if v <= actual),
        **{
            key: average(data, key) if key.endswith("mae") else sum(r[key] for r in data)
            for key in data[0]
            if key != "roi"
        },
    }, freq


def condition_on_setting(
    pairs: list[tuple[Row, Row]], idx: Lookup, *, fixed: bool
) -> tuple[Row, dict[int, int]]:
    """Fix the same setting within each specimen and vary who receives the detector image."""
    panels: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for pair in pairs:
        for e in pair:
            panels[e["specimen"], e["sem"], e["voltage"]].append(e["identifier"])
    groups = []
    expected: list[Row] = []
    observed = 0
    for keys in panels.values():
        actions = [idx[k, "sentinel"] for k in keys]
        initial = {k for k in keys if fixed and idx[k, "endpoint"]["purchased"] == "1"}
        n = sum(int(r["purchased"]) for r in actions) - len(initial)
        bill = sum(Decimal(r["paid_us"]) for r in actions)
        observed += sum(int(r["miss"]) for r in actions)
        options = []
        for extra in itertools.combinations([k for k in keys if k not in initial], n):
            selected = initial.union(extra)
            choice = [idx[k, "always" if k in selected else "first"] for k in keys]
            if sum(Decimal(r["paid_us"]) for r in choice) == bill:
                options.append(choice)
        groups.append([sum(int(r["miss"]) for r in v) for v in options])
        expected.extend(
            {"roi": idx[k, "first"]["roi"], "error": fmean(float(r[j]["error"]) for r in options)}
            for j, k in enumerate(keys)
        )
    freq = hist(groups)
    require(observed in freq, "Lost the executed assignment")
    return {
        "panels": len(groups),
        "movable": sum(len(g) > 1 for g in groups),
        "observed_miss": observed,
        "placements": sum(freq.values()),
        "as_good": sum(c for m, c in freq.items() if m <= observed),
        "uniform_miss": sum(fmean(g) for g in groups),
        "uniform_mae": average(expected, "error"),
    }, freq


def metrics(events: dict[str, Row], libs: list[str]) -> dict[tuple[str, str, str], Row]:
    """Rescore BSE, SE after compulsory BSE, and fusion from the registered binary masks."""
    compact = sg.Observations()
    refs = references(DATA, Dataset(DATA / "starter"))
    found = {}
    for k, e in events.items():
        rec = compact.index[k, 512]
        require(
            rec["fold"] == sd.fold(e)
            and all(
                int(rec[v + "_id"]) == e["views"][v + "_low"]["file_id"] for v in ("bse", "se")
            ),
            "Detector swap",
        )
        for bit, action in ((1, "low"), (2, "se"), (4, "both")):
            grid = (compact.data[512][int(rec["position"])] & bit) != 0
            packed = np.packbits(grid)
            key = "bse" if bit == 1 else action
            tag = {"grid_sha256": _digest(packed), "mask": rec[key + "_mask"]}
            found["compact", k, action] = mask_metrics(packed, 512, tag, refs[e["roi"]])
    if len(libs) > 1:
        official = bank.counts(bank.OUTPUT, list(events.values()))
        inputs = Ledger(bank.PRED)
        for lib in libs[1:]:
            side = (lib, 512)
            tags = read_csv(bank.OUTPUT / (lib + "-512.csv"))
            with np.load(bank.OUTPUT / (lib + "-512.npz"), allow_pickle=False) as archive:
                bitsets = archive["masks"]
            se = {r["case"]: r for r in tags if r["seed"] == "0"}
            for k, e in events.items():
                for action in ("low", "se", "both"):
                    if action == "se":
                        tag = se[k]
                        bits = bitsets[int(tag["index"])]
                        target = official[lib, 512, k]
                    else:
                        tag = inputs.entries[side, k, action]
                        bits = inputs.bits[side][int(tag["index"])]
                        target = inputs.count(e, side, action)
                    check_bill(tag, e)
                    m = mask_metrics(bits, 512, tag, refs[e["roi"]])
                    require(m["pixels"] == target, "Different issued area")
                    found[lib, k, action] = m
    return found


def _digest(a: np.ndarray) -> str:
    """Identify a probability array by its exact contents."""
    return hashlib.sha256(a.tobytes()).hexdigest()


def run(src: Path, out: Path) -> None:
    """Verify all 512 reports and publish the two distinct exchange distributions."""
    require(not out.exists(), "Input drift")

    events = {e["identifier"]: e for e in read_json(DATA / "episodes.json")}
    observations = read_csv(src / "cases.csv")
    libs = sorted({r["library"] for r in observations})
    require(libs in (["compact"], sorted(sg.LIBRARIES)), "Inconsistent libraries")
    # Keep compact first regardless of sort order in the underlying ledgers.
    measures = metrics(events, libs)
    pairs = sd.pairs(list(events.values()))
    assignments = []
    histograms: list[Row] = []
    controls: list[Row] = []
    settings: list[Row] = []
    reports = []
    summary = []
    for lib in libs:
        idx = {(r["case"], r["rule"]): r for r in observations if r["library"] == lib}
        for fixed in (True, False):
            head = {"library": lib, "scope": "conflict" if fixed else "all"}
            result, distribution = compare(pairs, idx, fixed=fixed)
            assignments.append({**head, **result})
            panel, other = condition_on_setting(pairs, idx, fixed=fixed)
            require(result["observed_miss"] == panel["observed_miss"], "Changed observed rule")
            controls.append({**head, **panel})
            settings.extend({**head, "miss": v, "assignments": n} for v, n in other.items())
            histograms.extend(
                {**head, "miss": v, "assignments": n} for v, n in distribution.items()
            )
        for rule in (*base.policy.RULES, "fusion"):
            details = []
            for k, e in events.items():
                r = idx[k, "always" if rule == "fusion" else rule]
                selected = "both" if rule == "fusion" else ("se" if int(r["purchased"]) else "low")
                m = measures[lib, k, selected]
                if rule != "fusion":
                    require(
                        int(r["final512"]) == m["pixels"] and float(r["error"]) == m["error_pp"],
                        "Report changed",
                    )
                details.append(
                    {
                        "library": lib,
                        "case": k,
                        "roi": e["roi"],
                        "specimen": e["specimen"],
                        "starter": e["standard"],
                        "rule": rule,
                        "readout": selected,
                        "paid_us": r["paid_us"],
                        "issued": int(r["issued"]),
                        **m,
                    }
                )
            for row in details:
                row["miss"] = row["wrong"]
                row["wrong"] = row["miss"] * row["issued"]
            reports.extend(details)
            for starter, sample in itertools.product((True, False), ("all", *SAMPLES)):
                part = [
                    r
                    for r in details
                    if r["starter"] == starter and (sample == "all" or r["specimen"] == sample)
                ]
                issued = [r for r in part if r["issued"]]
                summary.append(
                    {
                        "library": lib,
                        "rule": rule,
                        "cohort": "starter" if starter else "stress",
                        "specimen": sample,
                        "n": len(part),
                        "miss": sum(r["miss"] for r in part),
                        "dwell": average(part, "paid_us"),
                        "mae": average(part, "error_pp"),
                        "iou": average(part, "iou"),
                        "issued": len(issued),
                        "wrong": sum(r["wrong"] for r in issued),
                        "issued_iou": average(issued, "iou") if issued else None,
                    }
                )
    out.mkdir(parents=True)
    for k, data in (
        ("pairs", assignments),
        ("hist", histograms),
        ("settings", controls),
        ("setting-hist", settings),
        ("masks", reports),
        ("summary", summary),
    ):
        table(out / (k + ".csv"), data)
    dump(
        out / "result.json",
        {
            "source": sha(src / "result.json"),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    print(len(reports), "verified masks", len(assignments), "conditional distributions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=base.DEFAULT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.source, args.out)
