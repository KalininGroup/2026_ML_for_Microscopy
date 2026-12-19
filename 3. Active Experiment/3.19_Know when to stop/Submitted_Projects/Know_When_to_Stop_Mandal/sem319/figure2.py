"""Reproduce Figure 2 using the exact set B scans bought by the Otsu gate."""

import argparse
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from .dataset import LONG, QUICK, fields, prices, scan_id
from .figure import SPECS, plot_same_scans
from .files import REFERENCE, check, checked, new_folder, read_json, rows, write_csv
from .starter_shift2 import blocks, rebuild, upgrades

PANEL = "shift2"


def archived(name):
    manifest = read_json(REFERENCE / "checksums.json")
    return rows(checked(REFERENCE / name, manifest[name]))


def key(row):
    return int(row["scan"]), row["panel"], int(row["window"])


def schedule(starter):
    """Select by short-image risk alone. Neither labels nor model readouts enter here."""
    index = {key(r): r for r in starter}
    check(len(index) == len(starter) == 96, "Missing or duplicate starter crop")
    orders = []
    for spec, group in blocks(fields()):
        cases = [index.pop(key(site), None) for _, site in group]
        check(None not in cases, "Unexpected starter crop")
        risks = [float(r["risk_pp"]) for r in cases]
        selected = upgrades(risks)
        for i, (region, site) in enumerate(group):
            row = cases[i]
            buy = i in selected
            check(
                row["specimen"] == spec
                and (int(row["x"]), int(row["y"])) == (site["x"], site["y"])
                and row["short_sha256"] == site[QUICK]
                and row["long_sha256"] == (site[LONG] if buy else "")
                and (row["long"] != "") == buy,
                f"Starter crop or purchase mismatch at {key(site)}",
            )
            costs = prices(region)
            orders.append(
                {
                    "specimen": spec,
                    "scan": site["scan"],
                    "panel": PANEL,
                    "window": site["window"],
                    "x": site["x"],
                    "y": site["y"],
                    "risk_pp": risks[i],
                    "long_scan": scan_id(region, LONG) if buy else "",
                    "views": f"{QUICK}+{LONG}" if buy else QUICK,
                    "cost": round(costs[QUICK] + (costs[LONG] if buy else 0), 8),
                    "short_sha256": row["short_sha256"],
                    "long_sha256": row["long_sha256"],
                    "starter": float(row["long"] if buy else row["short"]),
                }
            )
    return orders


def pair(orders, outcomes):
    """Choose one of two precomputed BSE-only readings, never the adaptive policy."""
    choices = {}
    for row in outcomes:
        if row["panel"] == PANEL and row["method"] in ("quick_cap", "long_all"):
            k = key(row), row["method"]
            check(k not in choices, f"Duplicate controller reading at {k}")
            choices[k] = row
    check(len(choices) == 192, "Expected two BSE options for each of 96 crops")
    pairs = []
    for order in orders:
        k = key(order)
        short = choices.pop((k, "quick_cap"), None)
        long = choices.pop((k, "long_all"), None)
        check(short and long, f"Missing controller reading at {k}")
        chosen = long if order["long_scan"] else short
        ref = float(chosen["reference"])
        estimate = float(chosen["estimate"])
        issued = int(chosen["accepted"])
        check(
            chosen["views"] == order["views"]
            and float(chosen["cost"]) == order["cost"]
            and float(short["reference"]) == float(long["reference"])
            and all(0 <= v <= 1 for v in (ref, estimate, order["starter"]))
            and issued in (0, 1),
            f"Unmatched scans, cost, label or estimate at {k}",
        )
        first = 100 * abs(order["starter"] - ref)
        second = 100 * abs(estimate - ref)
        pairs.append(
            order
            | {
                "readout": chosen["method"],
                "controller": estimate,
                "controller_issued": issued,
                "reference": ref,
                "starter_error_pp": first,
                "controller_error_pp": second,
                "improvement_pp": first - second,
            }
        )
    check(not choices, "Unused controller readings")
    return pairs


def summarize(pairs):
    """Keep provisional values and compute the pooled means from all 96 rows."""
    summary = []
    for spec, label in {**SPECS, "all": "Pooled"}.items():
        group = [p for p in pairs if spec == "all" or p["specimen"] == spec]
        starter = mean(r["starter_error_pp"] for r in group)
        controller = mean(r["controller_error_pp"] for r in group)
        summary.append(
            {
                "specimen": label,
                "windows": len(group),
                "long": sum(bool(r["long_scan"]) for r in group),
                "dwell": round(sum(r["cost"] for r in group), 8),
                "starter_mae_pp": starter,
                "controller_mae_pp": controller,
                "reduction_pct": 100 * (1 - controller / starter),
                "closer": sum(r["improvement_pp"] > 0 for r in group),
                "tied": sum(r["improvement_pp"] == 0 for r in group),
                "worse": sum(r["improvement_pp"] < 0 for r in group),
                "provisional": sum(1 - r["controller_issued"] for r in group),
            }
        )
    return summary


def reproduce(output, outcomes=None, starter=None):
    records = archived("starter_shift2.csv")
    if starter is not None:
        fresh = rebuild(starter)
        write_csv(output / "starter_shift2.csv", fresh)
        saved = {key(r): r for r in records}
        for r in fresh:
            old = saved.pop(key(r), None)
            check(old is not None, f"Unexpected starter prediction at {key(r)}")
            check(
                all(
                    abs(float(old[c]) - v) < 1e-8
                    if c == "risk_pp"
                    else old[c] == str(v)
                    for c, v in r.items()
                ),
                f"Different starter prediction at {key(r)}",
            )
        check(not saved, "Incomplete starter rebuild")
        records = fresh
    orders = schedule(records)
    pairs = pair(
        orders, outcomes if outcomes is not None else archived("decisions.csv")
    )
    summary = summarize(pairs)
    write_csv(output / "figure2_pairs.csv", pairs)
    write_csv(output / "figure2_summary.csv", summary)
    plot_same_scans(summary, output)
    print(
        "\nFigure 2           Short  Long  Dwell  Starter (pp)  Controller (pp)  Closer"
    )
    for r in summary:
        print(
            f"{r['specimen']:<17} {r['windows']:>5} {r['long']:>5} {r['dwell']:>6.1f}"
            f" {r['starter_mae_pp']:>13.3f} {r['controller_mae_pp']:>16.3f} {r['closer']:>7}"
        )
    pooled = summary[-1]
    print(
        f"MAE fell by {pooled['reduction_pct']:.2f}%. "
        f"All {pooled['provisional']} provisional estimates included."
    )
    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--starter", type=Path, help="Rebuild Otsu from a prepared 9521d94 checkout"
    )
    parser.add_argument("--output", type=Path, help="New or empty destination")
    args = parser.parse_args()
    if args.output is None:
        Path("runs").mkdir(exist_ok=True)
        args.output = Path(mkdtemp(prefix="figure2-", dir="runs"))
    reproduce(new_folder(args.output), starter=args.starter)
    print("Figure and tables in", args.output)


if __name__ == "__main__":
    main()
