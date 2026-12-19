"""Replay a pair of readers, varying the training grid or one training exposure."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

import numpy as np
import scale_slot_data as sd
import scale_slots as sl
from common import PAPER, dump, read_csv, read_json, require, sha, table
from prediction_data import prediction_hash, read_grids
from scale_map import CELLS
from scale_slot_score import check_bill

if TYPE_CHECKING:
    from collections.abc import Callable


DEFAULT = PAPER / "study/scale-v1/square-orders"
PRED = sl.ROOT / "predictions"
ROUTES_USED = ("low", "both")
Row = dict[str, Any]
Reader = tuple[str, int]
Edge = tuple[Reader, Reader]
Pair = tuple[int, int]
EDGES: dict[str, Edge] = {
    "grid5": (("swap5", 256), ("swap5", 512)),
    "grid20": (("swap20", 256), ("swap20", 512)),
    "library256": (("swap5", 256), ("swap20", 256)),
    "library512": (("swap5", 512), ("swap20", 512)),
}
AXES = {"grid": ("grid5", "grid20"), "library": ("library256", "library512")}
ACTIONS = ("first", "conflict", "always")


class Ledger:
    """Read counts from charge-verified, sealed predictions only."""

    def __init__(self, path: Path) -> None:
        """Check storage and index identity without opening an evaluation tracing."""
        seal = read_json(path / "sealed.json")
        require(seal["count"] == sd.MASKS, "Unrecognised prediction bank")

        self.bits: dict[Reader, np.ndarray] = {}
        self.entries: dict[tuple[Reader, str, str], Row] = {}
        for reader in sorted({corner for pair in EDGES.values() for corner in pair}):
            pool, side = reader
            stem = f"{pool}-{side}"
            file = path / f"{stem}.json"

            require(
                read_json(file)
                == {
                    "request": seal["request"],
                    "outputs": {
                        f"{stem}.{s}": prediction_hash(path / f"{stem}.{s}")
                        for s in ("npy", "csv")
                    },
                },
                "Changed grid predictions",
            )
            grids = read_grids(path / f"{stem}.npy")
            require(
                grids.dtype == np.uint8 and grids.shape == (1608, side**2 // 8), "Bad grid shape"
            )
            self.bits[reader] = grids
            for i, rec in enumerate(read_csv(path / f"{stem}.csv")):
                if (
                    int(rec["seed"])
                    or rec["action"] not in ROUTES_USED
                    or rec["case"].startswith("single_")
                ):
                    continue
                key = reader, rec["case"], rec["action"]
                require(
                    key not in self.entries
                    and i == int(rec["index"])
                    and (rec["pool"], int(rec["side"])) == reader,
                    "Repeated or inconsistent key",
                )
                self.entries[key] = rec
        require(len(self.entries) == 133 * 4 * 2, "Incomplete ledger")

    def count(self, episode: Row, reader: Reader, action: str) -> int:
        """Expand a paid hard-grid measurement into a registered foreground count."""
        r = self.entries[reader, episode["identifier"], action]
        check_bill(r, episode)
        raw = self.bits[reader][int(r["index"])]
        require(hashlib.sha256(raw.tobytes()).hexdigest() == r["grid_sha256"], "Mask drift")
        return int(np.unpackbits(raw).sum()) * (CELLS // reader[1] ** 2)


def conflict(pair: Pair) -> bool:
    """Check exact integer pixel counts against twice the area tolerance."""
    require(min(pair) >= 0 and max(pair) <= CELLS, "Impossible pixel count")
    return 100 * abs(pair[0] - pair[1]) > 10 * CELLS


def decide(pair: Pair, request: Callable[[], Pair], rule: str) -> Row:
    """Make one decision using only observed scalar counts and a paid SE callback."""
    require(rule in ACTIONS, "Unknown purchase rule")
    flag = conflict(pair)
    buy = rule == "always" or (rule == "conflict" and flag)
    final = request() if buy else pair
    accept = not conflict(final)
    return {
        "rule": rule,
        "first_a": pair[0],
        "first_b": pair[1],
        "warn": int(flag),
        "bought": int(buy),
        "final_a": final[0],
        "final_b": final[1],
        "issued": int(accept),
        "estimate_pp": 100 * fmean(final) / CELLS,
    }


def play(ledger: Ledger, episode: Row, name: str, mode: str) -> Row:
    """Start from the paid short BSE in each scenario and never charge it twice."""
    edge = EDGES[name]
    one, two = edge
    events: list[str] = []

    def read(action: str) -> Pair:
        """Read the selected pair of model estimates for a single action."""
        require((events, action) in [([], "low"), (["low"], "both")], "Nonsequential access")
        events.append(action)
        return ledger.count(episode, one, action), ledger.count(episode, two, action)

    result = decide(read("low"), lambda: read("both"), mode)
    last = events[-1]
    require(len(events) == 1 + result["bought"], "Purchase mismatch")
    return {
        "case": episode["identifier"],
        "edge": name,
        **result,
        "dwell": str(sd.price(episode, last)),
        "requested": "bse_low;se_low" if result["bought"] else "bse_low",
        "passes256": 3 * sum(side == 256 for _, side in edge) * len(events),
        "passes512": 3 * sum(side == 512 for _, side in edge) * len(events),
    }


def run(out: Path, bank: Path = PRED) -> None:
    """Freeze scalar actions before scoring against the tracings."""
    require(not out.exists(), "Use the locked design and a fresh destination")

    ledger = Ledger(bank)
    episodes = [e for e in sd.population() if len(e["views"]) == 4]
    rows = [play(ledger, e, name, mode) for e in episodes for name in EDGES for mode in ACTIONS]
    require(len(rows) == 133 * 4 * 3, "Incomplete decisions")
    out.mkdir(parents=True)
    table(out / "actions.csv", rows)
    dump(
        out / "sealed.json",
        {
            "predictions": sha(bank / "sealed.json"),
            "count": len(rows),
            "outputs": {"actions.csv": sha(out / "actions.csv")},
        },
    )
    print(len(rows), "label-free actions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--predictions", type=Path, default=PRED)
    args = cli.parse_args()
    run(args.out, args.predictions)
