"""How much of the apparent microscope effect depends on a single measurement?"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from common import PAPER, read_csv, require, table

DATA = PAPER / "study/scale-v1"
OUT = PAPER / "study/follow-up/setting-removals.csv"
Row = dict[str, Any]


def matched(records: list[Row]) -> list[Row]:
    """Pair voltage-only and microscope-informed choices on the same image.

    Args:
        records: Both calibrated decisions for each test observation.

    Returns:
        Errors on field and microscope pairs that have both 5 and 20 kV measurements
        outside the training microscope.

    Raises:
        ValueError: A decision lacks its counterpart or the acquisition keys disagree.
    """
    voltage = {r["case"]: r for r in records if r["rule"] == "voltage"}
    setting = {r["case"]: r for r in records if r["rule"] == "setting"}
    require(
        len(records) == 2 * len(voltage) and voltage.keys() == setting.keys(), "Unmatched rules"
    )
    panels = defaultdict(list)
    for case, a in voltage.items():
        b = setting[case]
        require(
            all(a[k] == b[k] for k in ("fold", "specimen", "roi", "sem", "kv"))
            and a["image_ids"].split("+")[0] == b["image_ids"].split("+")[0],
            "Unmatched starting image",
        )
        if a["sem"] != "Helios NanoLab" and int(a["kv"]) in (5, 20):
            panels[a["roi"], a["sem"]].append(
                {
                    "case": case,
                    "field": a["roi"],
                    "microscope": a["sem"],
                    "kv": int(a["kv"]),
                    "voltage": float(a["error"]),
                    "setting": float(b["error"]),
                }
            )
    return [r for pair in panels.values() if {s["kv"] for s in pair} == {5, 20} for r in pair]


def estimate(rows: list[Row]) -> Row:
    """Recompute all denominators after deleting a case, including that field's weight."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["field"]].append(r)
    result: Row = {"observations": len(rows), "fields": len(groups)}
    for rule in ("voltage", "setting"):
        result[rule + "_mae"] = fmean(fmean(r[rule] for r in group) for group in groups.values())
        result[rule + "_misses"] = sum(r[rule] > 5 for r in rows)
    result["gain_pp"] = result["voltage_mae"] - result["setting_mae"]
    return result


def removals(rows: list[Row]) -> list[Row]:
    """Repeat the descriptive comparison without each observation, pair and field."""
    out = [{"omission": "none", "omitted": "", **estimate(rows)}]
    for unit in ("case", "pair", "field"):
        groups = defaultdict(list)
        for r in rows:
            key = f"{r['field']} / {r['microscope']}" if unit == "pair" else r[unit]
            groups[key].append(r)
        for label, drop in sorted(groups.items()):
            keep = [r for r in rows if r not in drop]
            out.append({"omission": unit, "omitted": label, **estimate(keep)})
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    options = cli.parse_args()
    pairs = matched(read_csv(DATA / "routing/cases.csv"))
    require(len(pairs) == 58 and not options.out.exists(), "Expected 29 pairs and a new file")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    table(options.out, removals(pairs))
