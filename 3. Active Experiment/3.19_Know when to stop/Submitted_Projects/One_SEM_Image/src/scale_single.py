"""Expose a single-grid limit of the two-grid warning at the same tolerance."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import scale_guard as sg
from common import DATA, PAPER, dump, read_json, require, sha, table
from scale_map import CELLS, digest_mask, restore
from scale_slot_data import fold

if TYPE_CHECKING:
    from collections.abc import Callable


OUTPUT = PAPER / "study/scale-v1/single-actions"
TWO = 0
METHODS = (TWO, 256, 512)
RULES = ("first", "extended", "always")
Row = dict[str, Any]


def decide(e: Row, side: int, rule: str, observe: Callable[[str, int], int]) -> Row:
    """Use one grid at both stages or repeat the deployed two-grid decision.

    A single value is passed twice to the same interval test, from one read.
    This makes conflict impossible without changing the endpoint condition.
    """
    require(side in METHODS and rule in RULES, "Bad readout")
    calls: list[str] = []

    def pair(name: str) -> tuple[int, int]:
        """Enforce detector order and return the counts required by the rule."""
        require(
            name == ("bse" if not calls else "se") and len(calls) < 2, "Unordered detector access"
        )
        calls.append(name)
        if side == TWO:
            return observe(name, 256), observe(name, 512)
        x = observe(name, side)
        return x, x

    action = sg.play(e, "compact", "se", rule, pair)
    require(action["purchased"] + 1 == len(calls), "Repeated payment")
    return {"grid": side, "passes": len(calls) * (6 if side == TWO else 3), **action}


def deploy(e: Row, obs: sg.Observations) -> list[Row]:
    """Read only the grid of the requested image using sealed hard decisions."""

    def read(name: str, n: int) -> int:
        """Count the segmented pixels on the selected grid after paying for the view."""
        rec = obs.index[e["identifier"], n]
        bit = {"bse": 1, "se": 2}[name]
        require(
            rec["fold"] == fold(e)
            and int(rec[name + "_id"]) == e["views"][name + "_low"]["file_id"],
            "Unexpected input image",
        )
        labels = (obs.data[n][int(rec["position"])] & bit) != 0
        require(digest_mask(restore(labels)) == rec[name + "_mask"], "Different measurement")
        return int(labels.sum()) * (CELLS // (n * n))

    return [decide(e, g, r, read) for g, r in itertools.product(METHODS, RULES)]


def run(out: Path) -> None:
    """Write all purchases, measurements and invoices before scoring."""
    require(not out.exists(), "Expected frozen inputs and new destination")

    obs = sg.Observations()
    rows = [r for e in read_json(DATA / "episodes.json") for r in deploy(e, obs)]
    require(len(rows) == 1197, "Missing decision")
    out.mkdir(parents=True)
    table(out / "actions.csv", rows)
    dump(
        out / "sealed.json",
        {
            "inputs": sha(sg.OUTPUT / "sealed.json"),
            "outputs": {"actions.csv": sha(out / "actions.csv")},
        },
    )
    print(len(rows), "paid actions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    run(cli.parse_args().out)
