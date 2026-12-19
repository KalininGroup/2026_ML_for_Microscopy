"""Reweight a complete panel of 48 matched condition sets without changing any fitted model."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from common import DATA, PAPER, SAMPLES, VIEWS, dump, read_csv, read_json, require, sha, table
from scale_account import CROP, REPETITIONS, SIDES, aggregate, partition

ARCH = PAPER / "study/scale-archive"
Row = dict[str, Any]


def complete(episodes: list[Row]) -> dict[int, Row]:
    """Select settings offering every detector and dwell category on all twelve fields."""
    settings: dict[tuple[str, int], list[Row]] = defaultdict(list)
    for e in episodes:
        settings[e["sem"], e["voltage"]].append(e)
    groups = [g for g in settings.values() if len({r["roi"] for r in g}) == 12]
    require(len(groups) == 4 and all(len(g) == 12 for g in groups), "Incomplete setting panel")
    library = {}
    for e in itertools.chain.from_iterable(groups):
        require(set(e["views"]) == set(VIEWS), "Missing matched image")
        for view, item in e["views"].items():
            library[item["file_id"]] = {
                "view": view,
                "roi": e["roi"],
                "specimen": e["specimen"],
                "setting": f"{e['sem']} {e['voltage'] // 1000} kV",
            }
    require(
        len(library) == 192 and len({u["roi"] for u in library.values()}) == 12,
        "Repeated or inconsistent field",
    )
    return library


def read_panel() -> list[Row]:
    """Reconstruct equal-field contributions from confusion counts on the same 192 images."""
    path = ARCH / "counts.csv.gz"
    inventory = DATA / "episodes.json"

    panel = complete(read_json(inventory))
    rows = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for x in csv.DictReader(stream):
            k = int(x["image_id"])
            if (
                k not in panel
                or x["model"] != "dinov2"
                or int(x["k"])
                or int(x["tile"])
                or x["train"] != x["deploy"]
            ):
                continue
            data = panel[k]
            counts = tuple(int(x[key]) for key in ("cm00", "cm01", "cm10", "cm11"))
            require(
                (x["roi"], x["sample"], x["view"]) == (data["roi"], data["specimen"], data["view"])
                and sum(counts) == CROP
                and sum(counts[2:]) == int(x["truth"]),
                "Source mismatch",
            )
            rows.append(
                {
                    **data,
                    "image": k,
                    "seed": int(x["seed"]),
                    "side": int(x["train"]),
                    "source": "initial" if data["view"] == "bse_low" else "others",
                    **partition(*counts),
                }
            )
    expected = set(itertools.product(panel, REPETITIONS, SIDES))
    require(
        len(rows) == len(expected)
        and {(r["image"], r["seed"], r["side"]) for r in rows} == expected,
        "Incomplete matched panel",
    )
    return rows


def crossing(first: float, remaining: float) -> float | None:
    """Return a descriptive interior equality of two linearly reweighted average errors."""
    if first * remaining >= 0:
        return None
    return -remaining / (first - remaining)


def comparison(rows: list[Row]) -> Row:
    """Keep the difference of changes distinct from the signs of both changes."""
    rates = {}
    for source in ("initial", "others"):
        subset = [r for r in rows if r["source"] == source]
        rates[source] = fmean(r["error_pp"] for r in subset if r["side"] == 1024) - fmean(
            r["error_pp"] for r in subset if r["side"] == 512
        )
    x, y = rates["initial"], rates["others"]
    return {
        "short_change_pp": x,
        "other_change_pp": y,
        "differential_pp": x - y,
        "equal_mix_pp": (x + 3 * y) / 4,
        "equal_error_share": crossing(x, y),
    }


def run(out: Path) -> None:
    """Reproduce the cohort crossover and its sensitivity to specimen and setting omissions."""
    rows = read_panel()
    groups = []
    for region, seed, side, source in itertools.product(
        ("macro", *SAMPLES, "without_as_cast"), (0, *REPETITIONS), SIDES, ("initial", "others")
    ):
        restrict = region == "without_as_cast"
        subset = [
            r
            for r in rows
            if r["side"] == side
            and r["source"] == source
            and (not restrict or r["specimen"] != "AsCast")
        ]
        row = aggregate(subset, seed, "macro" if restrict else region)
        groups.append({**row, "region": region, "side": side, "source": source})
    changed = []
    for field in ("seed", "specimen", "setting"):
        for name in sorted({r[field] for r in rows}):
            for keep in (True, False):
                use = [r for r in rows if (r[field] == name) == keep]
                changed.append(
                    {
                        "group": field,
                        "value": name,
                        "subset": "only" if keep else "without",
                        **comparison(use),
                    }
                )
    whole = comparison(rows)
    changed.append({"group": "all", "value": "all", "subset": "all", **whole})
    old = ARCH / "crossover.csv"

    old_terms = [
        r for r in read_csv(old) if r["panel"] == "all_four_settings" and r["view"] in VIEWS
    ]
    require(len(old_terms) == 4, "Lost view")
    for group in groups:
        if group["region"] == "macro" and group["seed"] == 0 and group["side"] in (512, 1024):
            avg = fmean(
                float(r["mae" + str(group["side"]) + "_pp"])
                for r in old_terms
                if (r["view"] == "bse_low") == (group["source"] == "initial")
            )
            require(abs(group["error_pp"] - avg) < 1e-8, "Mismatch with matched contrast")
    out.mkdir(exist_ok=False, parents=True)
    table(out / "grids.csv", groups)
    table(out / "changes.csv", changed)
    dump(
        out / "manifest.json",
        {
            "source": sha(ARCH / "counts.csv.gz"),
            "crossover": sha(old),
            "panel": sha(DATA / "episodes.json"),
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )
    print(len(groups), "groups", whole)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
