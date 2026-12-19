"""Evaluate the sealed mixture decisions, fixed controls and separate hindsight envelopes."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from field_replay import Dataset
from scale_map import CELLS, digest_mask
from scale_slot_data import pairs
from scale_weight import ANCHORS, BANK, DESIGNS, SIDE, counts
from scale_weight_pick import OUT, PINS, check_bank

Row = dict[str, Any]
TARGET = PAPER / "study/scale-v1/weights"
NAMED = ("bse", "fusion", "se", "voltage_reference")
TRAINED = tuple(f"{k}_{j}" for k in ("three", "dense") for j in DESIGNS)
ORACLE = ("two_known", "three_known", "dense_known")


def indices(
    e: Row, lookup: dict[tuple[str, str, int, str, str], int], deviation: list[int]
) -> dict[str, int]:
    """Separate actions available from the pair and its metadata from hindsight actions."""
    actions = dict(
        zip(NAMED, (*ANCHORS, {5000: 100, 10000: 50, 20000: 0}[e["voltage"]]), strict=True)
    )
    for rule in TRAINED:
        family, mode = rule.split("_")
        actions[rule] = lookup[e["fold"], e["sem"], e["voltage"], family, mode]
    for label, opts in zip(ORACLE, [(0, 100), ANCHORS, tuple(range(101))], strict=True):
        actions[label] = min(opts, key=lambda k: (deviation[k], abs(k - 50), k))
    return actions


def heldout(root: Path, chosen: Path) -> list[Row]:
    """Rebuild the test counts only after verifying the frozen fold assignments."""
    pick = read_json(chosen / "sealed.json")

    lookup = {
        (r["fold"], r["sem"], int(r["voltage"]), r["family"], r["requested"]): int(r["se_weight"])
        for r in read_csv(chosen / "lookup.csv")
    }
    require(len(lookup) == pick["rows"] == 216, "Wrong settings count")
    source, codes = check_bank(root)
    reader = Dataset(DATA / "starter")
    truth = read_json(PINS)
    result = []
    for r in source:
        if r["train"] != r["fold"]:
            continue
        label = reader.label(r["roi"])
        require(digest_mask(label) == truth[r["roi"]], "Changed test mask")
        target = int(label.sum())
        values = (counts(codes[r["index"]]) * (CELLS // (SIDE * SIDE))).tolist()
        distances = [abs(k - target) for k in values]
        actions = indices(r, lookup, distances)
        result.append(
            {**r, "target": target, "distances": distances, "options": actions, "values": values}
        )
    require(len(result) == 133, "Missing outer rows")
    return result


def weight_values(group: list[Row], *, paired: bool) -> list[Fraction]:
    """Both voltages contribute equally, then each field and its matched observations."""
    keys = [(r["voltage"] if paired else 0, r["roi"]) for r in group]
    ns = Counter(keys)
    fields = Counter(k for k, _ in ns)
    weights = [Fraction(1, len(fields) * fields[k] * ns[k, f]) for k, f in keys]
    require(sum(weights) == 1, "Bad aggregate weights")
    return weights


def aggregate(group: list[Row], name: str, sample: str) -> list[Row]:
    """Tabulate identical invoices for 101 settings and 13 reporting alternatives."""
    weights = weight_values(group, paired=name == "pairs")
    dwell = sum(w * Fraction(r["dwell"]) for w, r in zip(weights, group, strict=True))
    out = []
    for rule in (*NAMED, *TRAINED, *ORACLE, *range(101)):
        selected = [r["options"][rule] if isinstance(rule, str) else rule for r in group]
        errors = [r["distances"][w] for r, w in zip(group, selected, strict=True)]
        miss = [e * 20 > CELLS for e in errors]
        mae = sum(w * e for w, e in zip(weights, errors, strict=True)) * 100 / CELLS
        out.append(
            {
                "group": name,
                "specimen": sample,
                "rule": rule if isinstance(rule, str) else "fixed",
                "weight": -1 if isinstance(rule, str) else rule,
                "n": len(group),
                "fields": len({r["roi"] for r in group}),
                "misses": sum(miss),
                "mae": float(mae),
                "worst": max(errors) * 100 / CELLS,
                "miss_rate": float(sum(w for w, x in zip(weights, miss, strict=True) if x)),
                "dwell": float(dwell),
            }
        )
    return out


def evaluate(rows: list[Row]) -> list[Row]:
    """Evaluate matched observations at each voltage and wider coverage panels."""
    series = read_json(DATA / "episodes.json")
    matched = {e["identifier"] for pair in pairs(series) for e in pair}
    starter = {e["identifier"] for e in series if e["standard"]}
    both = [r for r in rows if r["case"] in matched]
    groups = {
        "pairs": both,
        "match5": [r for r in both if r["voltage"] == 5000],
        "match20": [r for r in both if r["voltage"] == 20000],
        "starter": [r for r in rows if r["case"] in starter],
        "stress": [r for r in rows if r["case"] not in starter],
        "outside": [r for r in rows if r["sem"] != "Helios NanoLab"],
    }
    require(list(map(len, groups.values())) == [58, 29, 29, 12, 121, 97], "Changed test groups")
    out = []
    for g, collect in groups.items():
        out += aggregate(collect, g, "all")
        for spec in sorted({r["specimen"] for r in collect}):
            out += aggregate([r for r in collect if r["specimen"] == spec], g, spec)
    return out


def passes(lookup: dict[tuple[str, str], Row], name: str, baseline: str) -> bool:
    """Require fewer misses, no voltage worse, and strictly lower mean error."""
    a, b = lookup["pairs", name], lookup["pairs", baseline]
    return (
        a["misses"] < b["misses"]
        and a["mae"] < b["mae"]
        and all(
            lookup[v, name]["misses"] <= lookup[v, baseline]["misses"]
            for v in ("match5", "match20")
        )
    )


def run(bank: Path, chosen: Path, out: Path) -> None:
    """Publish all settings and all curve results, including the optimistic controls."""
    require(not out.exists(), "Expected new destination")
    rows = heldout(bank, chosen)
    summaries = evaluate(rows)
    named = {
        (r["group"], r["rule"]): r
        for r in summaries
        if r["specimen"] == "all" and r["rule"] != "fixed"
    }
    verdict = {
        family: {
            b: passes(named, family + "_setting", b)
            for b in (
                family + "_global",
                family + "_voltage",
                "fusion",
                "se",
                "bse",
                "voltage_reference",
            )
        }
        for family in ("three", "dense")
    }
    out.mkdir(parents=True)
    table(out / "summary.csv", summaries)
    table(
        out / "cases.csv",
        [
            {
                **{k: v for k, v in r.items() if k not in ("distances", "values", "options")},
                "method": m,
                "se_weight": w,
                "pixels": r["values"][w],
                "miss": int(r["distances"][w] * 20 > CELLS),
                "error": r["distances"][w] * 100 / CELLS,
            }
            for r in rows
            for m, w in r["options"].items()
        ],
    )
    table(
        out / "curves.csv",
        [{"case": r["case"], **{str(k): x for k, x in enumerate(r["values"])}} for r in rows],
    )
    dump(
        out / "result.json",
        {
            "lookup": sha(chosen / "sealed.json"),
            "outputs": {f.name: sha(f) for f in out.iterdir()},
            "outperforms": verdict,
        },
    )
    print(len(summaries), "checks", verdict)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=TARGET)
    cli.add_argument("--lookup", type=Path, default=OUT)
    cli.add_argument("--bank", type=Path, default=BANK)
    args = cli.parse_args()
    run(args.bank, args.lookup, args.out)
