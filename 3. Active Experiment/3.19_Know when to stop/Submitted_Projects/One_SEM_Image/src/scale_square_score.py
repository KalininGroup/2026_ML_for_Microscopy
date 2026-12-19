"""Score frozen exposure orders and separate initial accuracy from the value of a request."""

from __future__ import annotations

import argparse
import itertools
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import scale_slot_data as sd
import scale_square as sq
import scale_square_summary as ss
from common import DATA, PAPER, SAMPLES, dump, read_csv, read_json, require, sha, table
from scale_map import CELLS

Row = dict[str, Any]
DEFAULT = PAPER / "study/scale-v1/square"


def load_orders(path: Path) -> dict[tuple[str, str, str], Row]:
    """Cross-check the receipt, source and all exposures before accessing references."""
    receipt = read_json(path / "sealed.json")

    records = read_csv(path / "actions.csv")
    orders = {(r["case"], r["edge"], r["rule"]): r for r in records}
    inputs = [e for e in sd.population() if len(e["views"]) == 4]
    require(len(orders) == len(records) == receipt["count"] == 1596, "Incomplete exposure orders")
    ledger = sq.Ledger(sq.PRED)
    for e, edge, mode in itertools.product(inputs, sq.EDGES, sq.ACTIONS):
        replay = sq.play(ledger, e, edge, mode)
        require(
            orders[e["identifier"], edge, mode] == {k: str(v) for k, v in replay.items()},
            "Replay mismatch",
        )
    return orders


def corners(orders: dict[tuple[str, str, str], Row], key: str) -> dict[str, dict[str, sq.Pair]]:
    """Check that the two axes really share all four hard percentages in each scenario."""
    recorded = {}
    for mode in ("first", "always"):
        values = {
            name: (
                int(orders[key, name, mode]["final_a"]),
                int(orders[key, name, mode]["final_b"]),
            )
            for name in sq.EDGES
        }
        check = [
            (*values["grid5"], *values["grid20"]),
            (
                values["library256"][0],
                values["library512"][0],
                values["library256"][1],
                values["library512"][1],
            ),
        ]
        require(check[0] == check[1], "Nonidentical corners")
        recorded[mode] = values
    return recorded


def score_one(
    entry: Row,
    e: Row,
    truth: int,
    initial: sq.Pair,
    fused: sq.Pair,
    shared: Row,
) -> Row:
    """Compute forced and conditional errors, keeping withheld expenditure."""
    ask = int(entry["bought"])
    price = sd.price(e, "low")
    extra = sd.price(e, "both") - price
    dwell = Decimal(entry["dwell"])
    start_error = 100 * abs(sum(initial) - 2 * truth) / (2 * CELLS)
    se_error = 100 * abs(sum(fused) - 2 * truth) / (2 * CELLS)
    error = se_error if ask else start_error
    require(
        0 <= truth <= CELLS
        and ask in (0, 1)
        and dwell == price + ask * extra
        and extra > 0
        and abs(error - abs(float(entry["estimate_pp"]) - 100 * truth / CELLS)) < 1e-12,
        "Inconsistent cost or error",
    )
    wrong = int(error > 5)
    issued = int(entry["issued"])
    return {
        "case": e["identifier"],
        "roi": e["roi"],
        "specimen": e["specimen"],
        "sem": e["sem"],
        "kv": e["voltage"] // 1000,
        "edge": entry["edge"],
        "rule": entry["rule"],
        "bought": ask,
        "passes256": int(entry["passes256"]),
        "passes512": int(entry["passes512"]),
        "extra256": int(entry["passes256"]) // 2 if ask else 0,
        "extra512": int(entry["passes512"]) // 2 if ask else 0,
        "initial": str(price),
        "extra": str(extra),
        "dwell": float(dwell),
        "traced": truth,
        "base_error": start_error,
        "se_error": se_error,
        "error": error,
        "loss": error + ss.PRICE * float(dwell),
        "hits": ask * int(start_error > 5),
        "rescued": int(start_error > 5 >= error),
        "induced": int(error > 5 >= start_error),
        "miss": wrong,
        "issued": issued,
        "wrong": issued * wrong,
        "issued_error_sum": issued * error,
        "gross": start_error - error,
        "net": start_error - error - ss.PRICE * ask * float(extra),
        **shared,
    }


def score_case(
    orders: dict[tuple[str, str, str], Row],
    e: Row,
    truth: int,
) -> tuple[list[Row], list[Row]]:
    """Bind the common centre and exact excess spread to both assignments."""
    key = e["identifier"]
    points = corners(orders, key)
    rows, proofs = [], []
    for axis, (one, two) in sq.AXES.items():
        shared = {}
        for rule, by_edge in points.items():
            m = ss.geometry(by_edge[one], by_edge[two], truth)
            prefix = "se_" if rule == "always" else ""
            for k in ("common", "excess"):
                shared[prefix + k] = m[k]
            proofs.append({"case": key, "axis": axis, "mode": rule, "traced": truth, **m})
        for edge, mode in itertools.product((one, two), sq.ACTIONS):
            rows.append(
                score_one(
                    orders[key, edge, mode],
                    e,
                    truth,
                    points["first"][edge],
                    points["always"][edge],
                    shared,
                )
            )
    return rows, proofs


def groups(series: list[Row]) -> dict[str, set[str]]:
    """Separate the primary analysis from orientation, coverage and subgroup summaries."""
    declared = sd.cohorts(series)
    matched = declared["pair5"] + declared["pair20"]
    populations = {
        "matched": matched,
        **{name: declared[name] for name in ("pair5", "pair20", "starter", "stress")},
    }
    output = {}
    for label, episodes in populations.items():
        output[label] = {e["identifier"] for e in episodes}
        for field in ("specimen", "sem"):
            if field == "sem" and label in ("starter", "stress"):
                continue
            for key in sorted({e[field] for e in episodes}):
                output[f"{label}/{key}"] = {e["identifier"] for e in episodes if e[field] == key}
    require(
        len(output["matched"]) == 58 and len({e["roi"] for e in matched}) == 12,
        "Wrong test population",
    )
    return output


def run(source: Path, out: Path) -> None:
    """Verify inputs, reconstruct all 1,596 actions and record every declared contrast."""
    require(not out.exists(), "Choose a new score folder")
    orders = load_orders(source)
    series = sd.population()
    truth = {}
    for roi in {e["roi"] for e in series}:
        k = f"starter/labels/{roi}.npy"

        image = np.load(DATA / k, allow_pickle=False)
        require(image.shape == (1024, 1024) and image.dtype == np.bool_, "Bad reference type")
        truth[roi] = int(image.sum())
    require(
        len(truth) == 12 and {e["specimen"] for e in series} == set(SAMPLES), "Unexpected fields"
    )
    cases: list[Row] = []
    geometry: list[Row] = []
    for e in series:
        if len(e["views"]) == 4:
            scores, checks = score_case(orders, e, truth[e["roi"]])
            cases.extend(scores)
            geometry.extend(checks)
    summaries: dict[str, list[Row]] = {"edges.csv": [], "strategies.csv": [], "contrasts.csv": []}
    for group, ids in groups(series).items():
        rows = [r for r in cases if r["case"] in ids]
        require(len(rows) == 12 * len(ids), "Missing group assignments")
        edges, strategies, contrast = ss.aggregate(rows)
        for k, entries in zip(summaries, (edges, strategies, [contrast]), strict=True):
            summaries[k].extend({"group": group, **r} for r in entries)
    out.mkdir(parents=True)
    tables = {"cases.csv": cases, "geometry.csv": geometry, **summaries}
    for name, payload in tables.items():
        table(out / name, payload)
    dump(
        out / "result.json",
        {
            "input": sha(source / "sealed.json"),
            "price": ss.PRICE,
            "outputs": {f: sha(out / f) for f in tables},
        },
    )
    print(len(cases), "actions", len(geometry), "checks", summaries["contrasts.csv"][0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--orders", type=Path, default=sq.DEFAULT)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.orders, args.out)
