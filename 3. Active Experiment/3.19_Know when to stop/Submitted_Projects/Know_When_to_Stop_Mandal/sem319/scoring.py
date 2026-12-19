"""Open annotations only after the acquisition trace has been sealed."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .dataset import (
    LONG,
    QUICK,
    SE,
    SIZE,
    crop,
    data_file,
    fields,
    locations,
    pixel_hash,
    prices,
    scan_id,
)
from .files import DATA, check, checked, read_json, rows, sha, write_csv, write_json
from .policy import METHODS
from .readouts import EPS, TOL
from .replay import map_path, source_hashes
from .starter import iou


def position(row):
    """Join on the field and the named window, never on a CSV row number."""
    return int(row["scan"]), row["panel"], int(row["window"])


def target_layer(region):
    height, width = region["original_hw"]
    path = data_file(f"targets/{scan_id(region)}.npz")
    with np.load(path, allow_pickle=False) as archive:
        layer = np.unpackbits(archive["layer"], count=height * width)
    return layer.reshape(height, width).astype(bool)


def validate_trace(output, maps):
    lock = read_json(output / "locked.json")
    check(lock["methods"] in (list(METHODS), ["unified"]), "Unexpected policy set")
    check(
        lock["sources"] == source_hashes() and lock["tolerance_pp"] == TOL,
        "Source or tolerance changed",
    )
    checked(DATA / "checksums.json", lock["data"])
    check(lock["rebuilt"] == (maps is not None), "Different map source")
    for region in fields():
        path = map_path(scan_id(region), maps, lock["full"])
        checked(path, lock["maps"][path.name])
    for name in ("trace.csv", "masks.npz", "controls.csv", "alternatives.csv"):
        if name in lock["files"]:
            checked(output / name, lock["files"][name])
    return lock


def validate_order(order, region, site, budget):
    key = position(order)
    for k in ("x", "y"):
        check(int(order[k]) == site[k], f"Wrong {k} at {key}")
    check(
        order["specimen"] == region["specimen"] and order["roi"] == region["roi"],
        f"Wrong field at {key}",
    )
    views = order["views"].split("+")
    check(views in ([QUICK], [QUICK, SE], [QUICK, LONG]), "Invalid view sequence")
    check(order["quick_sha256"] == site[QUICK], "Wrong initial image")
    check(
        order["extra_sha256"] == (site[views[1]] if len(views) == 2 else ""),
        "Wrong follow-up image",
    )
    costs = prices(region)
    expected = sum(costs[v] for v in views)
    check(float(order["cap"]) == budget and expected <= budget + EPS, "Exceeded budget")
    check(abs(float(order["cost"]) - expected) < EPS, "Cost mismatch")
    check(
        float(order["first_charge"]) == costs[QUICK]
        and float(order["extra_charge"]) == (costs[views[1]] if len(views) == 2 else 0),
        "Charge mismatch",
    )


def alternative_orders(scenario):
    for method, point, release, price in (
        ("quick_cap", "quick", "quick_ok", "quick_cost"),
        ("quick_mean", "quick_mean", "mean_ok", "quick_cost"),
        ("long_all", "long", "long_ok", "long_cost"),
    ):
        repeat = method == "long_all"
        yield {
            "method": method,
            "estimate": scenario[point],
            "accepted": scenario[release],
            "views": QUICK + "+" + LONG if repeat else QUICK,
            "cost": scenario[price],
            "encodes": int(scenario["quick_encodes"]) + int(repeat),
        }


def outcome(site, region, order, target, packed):
    point = float(order["estimate"])
    reference = float(target.mean())
    error = 100 * abs(point - reference)
    accepted = int(order["accepted"])
    check(0 <= point <= 1 and accepted in (0, 1), "Invalid decision")
    state = ("correct" if error <= TOL else "wrong") if accepted else "flag"
    overlap = area = None
    if packed is not None:
        check(pixel_hash(packed) == order["mask_sha256"], "Mask digest mismatch")
        mask = np.unpackbits(packed).reshape(SIZE, SIZE).astype(bool)
        overlap, area = iou(mask, target), float(mask.mean())
    return {
        "panel": site["panel"],
        "scan": site["scan"],
        "window": site["window"],
        "x": site["x"],
        "y": site["y"],
        "specimen": region["specimen"],
        "roi": region["roi"],
        "method": order["method"],
        "views": order["views"],
        "estimate": point,
        "reference": reference,
        "error_pp": error,
        "accepted": accepted,
        "state": state,
        "iou": overlap,
        "mask_fraction": area,
        "cost": float(order["cost"]),
        "encodes": int(order["encodes"]),
        "mask_sha256": order.get("mask_sha256", ""),
        "steps": order.get("steps", ""),
    }


def summarize(records):
    issued = [r for r in records if r["accepted"]]
    n, reports = len(records), len(issued)
    wrong = sum(r["state"] == "wrong" for r in issued)
    overlaps = [r["iou"] for r in records if r["iou"] is not None]
    return {
        "n": n,
        "reports": reports,
        "correct": reports - wrong,
        "wrong": wrong,
        "flags": n - reports,
        "coverage": reports / n,
        "wrong_all": wrong / n,
        "wrong_reported": wrong / reports if reports else None,
        "full_mae_pp": mean(r["error_pp"] for r in records),
        "issued_mae_pp": mean(r["error_pp"] for r in issued) if reports else None,
        "mean_iou": mean(overlaps) if overlaps else None,
        "cost": round(sum(r["cost"] for r in records), 8),
        "encodes": sum(r["encodes"] for r in records),
        "se": sum(r["views"].endswith("+" + SE) for r in records),
        "long": sum(r["views"].endswith(LONG) for r in records),
    }


def metrics(records):
    groups = defaultdict(list)
    for r in records:
        panels = [r["panel"]]
        if r["panel"] in ("interior", "edge"):
            panels.append("development")
        for panel in panels:
            for specimen in ("all", r["specimen"]):
                groups[panel, specimen, r["method"]].append(r)
    return [
        dict(panel=panel, specimen=specimen, method=method, **summarize(group))
        for (panel, specimen, method), group in groups.items()
    ]


def score(output, maps=None):
    lock = validate_trace(output, maps)
    orders = rows(output / "trace.csv")
    if len(lock["methods"]) > 1:
        orders.extend(rows(output / "controls.csv"))
    index = {(position(r), r["method"]): r for r in orders}
    check(len(index) == len(orders), "Duplicate order")
    scenarios = {}
    if "alternatives.csv" in lock["files"]:
        scenarios = {position(r): r for r in rows(output / "alternatives.csv")}
        check(
            len(scenarios) == (108 if lock["full"] else 12), "Missing control positions"
        )

    outcomes = []
    with np.load(output / "masks.npz", allow_pickle=False) as masks:
        for region in fields():
            layer = target_layer(region)
            for site in locations(region):
                if not lock["full"] and site["panel"] != "centre":
                    continue
                target = crop(layer, site)
                key = position(site)
                for method in lock["methods"]:
                    order = index.pop((key, method))
                    validate_order(order, region, site, lock["budget"])
                    packed = masks[order["mask_sha256"]]
                    outcomes.append(outcome(site, region, order, target, packed))
                if key in scenarios:
                    for order in alternative_orders(scenarios.pop(key)):
                        outcomes.append(outcome(site, region, order, target, None))
    check(not index and not scenarios, "Unused orders")
    report = metrics(outcomes)
    write_csv(output / "outcomes.csv", outcomes)
    write_csv(output / "metrics.csv", report)
    write_json(
        output / "scored.json",
        {
            name: sha(output / name)
            for name in ("locked.json", "metrics.csv", "outcomes.csv")
        },
    )
    return outcomes, report
