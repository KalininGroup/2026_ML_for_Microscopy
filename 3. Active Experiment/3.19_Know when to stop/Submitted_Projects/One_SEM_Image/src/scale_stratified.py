"""Stress the common-weight comparison with one hindsight weight per fold or voltage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from common import PAPER, dump, require, sha, table
from scale_continuum import DEPOSIT, D, cohorts, load, refine, targets, units
from scale_map import CELLS

Row = dict[str, Any]
OUT = PAPER / "study/scale-v1/stratified"
PARTS = {"common": (), "voltage": ("voltage",), "fold": ("fold",), "both": ("fold", "voltage")}


def partition(rows: list[Row], matched: list[int]) -> tuple[list[Row], np.ndarray]:
    """Restrict the original integer measure to each block, with no renormalisation."""
    scale = units({"pairs": matched}, rows)[0]
    masks: list[np.ndarray] = []
    records = []
    for name, attrs in PARTS.items():
        by: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i in matched:
            by[tuple(str(rows[i][attr]) for attr in attrs)].append(i)
        start = len(masks)
        for key, ids in sorted(by.items()):
            w = np.zeros_like(scale)
            w[ids] = scale[ids]
            masks.append(w)
            records.append(
                {
                    "split": name,
                    "subset": "+".join(key) or "all",
                    "n": len(ids),
                    "units": int(w.sum()),
                }
            )
        require(np.array_equal(sum(masks[start:]), scale), "Split lost observations")
    return records, np.stack(masks)


def run(out: Path) -> None:
    """Let every block optimise each objective independently even with test traces."""
    require(not out.exists(), "Expected new destination")
    rows, envelopes = load(DEPOSIT)
    matched = cohorts(rows)["pairs"]
    blocks, weights = partition(rows, matched)
    require(len(blocks) == 12 and weights[0].sum() == 144, "Missing matched stratum")
    truth = np.array([r["target"] for r in rows], dtype=np.int64)[:, None]
    anchors = np.array([r["values"] for r in rows], dtype=np.int64)
    edges, low, high = refine(envelopes, truth, weights, anchors)
    observed = targets(
        np.array(
            [
                [r["distances"][r["options"][rule]] for r in rows]
                for rule in ("three_voltage", "three_setting")
            ]
        ).T,
        weights,
    )
    for i, rec in enumerate(blocks):
        for j, key in enumerate(("miss", "field_miss", "error_pixels")):
            best = high[j, i].argmin()
            rec[key + "_lo"] = int(low[j, i].min())
            rec[key + "_hi"] = int(high[j, i, best])
            rec[key + "_weight_num"] = int(edges[best])
            rec[key + "_voltage"] = int(observed[j, i, 0])
            rec[key + "_setting"] = int(observed[j, i, 1])
    summary = []
    for name in PARTS:
        keys = [x for x in blocks if x["split"] == name]
        totals: Row = {"split": name, "weights": len(keys)}
        for col in ("miss", "field_miss", "error_pixels"):
            for kind in ("lo", "hi", "voltage", "setting"):
                field = col + "_" + kind
                value = sum(x[field] for x in keys)
                label = "mae" if col == "error_pixels" else col
                totals[label + "_" + kind] = (
                    value * 100 / (144 * CELLS) if label == "mae" else value
                )
        summary.append(totals)
        print(totals)
    out.mkdir(parents=True)
    table(out / "summary.csv", summary)
    table(out / "blocks.csv", blocks)
    table(
        out / "partition.csv",
        [{"start": int(x), "stop": int(edges[i + 1])} for i, x in enumerate(edges[:-1])],
    )
    dump(
        out / "manifest.json",
        {
            "source": sha(DEPOSIT / "sealed.json"),
            "scale": D,
            "intervals": len(edges) - 1,
            "outputs": {f.name: sha(f) for f in out.glob("*.csv")},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    run(cli.parse_args().out)
