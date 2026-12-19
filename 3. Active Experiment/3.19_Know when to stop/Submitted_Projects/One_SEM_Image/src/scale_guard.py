"""Replay a retrospective check for apparently consistent empty or full fields."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from common import DATA, PAPER, dump, read_json, require, sha, table
from scale_detector import OUTPUT
from scale_detector_score import _sealed
from scale_map import CELLS, digest_mask, restore
from scale_slot_data import fold, price
from scale_square import PRED, Ledger

if TYPE_CHECKING:
    from collections.abc import Callable

Pair = tuple[int, int]
Row = dict[str, Any]

CONTROL = PAPER / "study/scale-v1/guard-actions"
EXTRA = PAPER / "study/scale-v1/guard-extra-actions"
POLICIES = ("first", "conflict", "extended", "always")
LIBRARIES = ("compact", "swap5", "swap20")


class Observations:
    """Give each arm a paid, count-only interface to already sealed detector results."""

    def __init__(self) -> None:
        """Pair both prediction grids by acquisition before scoring any estimates."""
        logs, self.data = _sealed(OUTPUT)
        self.index = {(r["case"], int(r["side"])): r for r in logs}
        require(len(self.index) == 266, "Expected both detectors on all trials")

    def get(self, e: Row, report: str) -> Pair:
        """Decode only the selected measurement mask from the verified pair deposit."""

        def count(g: int) -> int:
            """Convert the foreground count on one grid to pixels on the reference grid."""
            r = self.index[e["identifier"], g]
            require(
                r["fold"] == fold(e)
                and int(r["bse_id"]) == e["views"]["bse_low"]["file_id"]
                and int(r["se_id"]) == e["views"]["se_low"]["file_id"],
                "Different view pair",
            )
            flag = {"bse": 1, "se": 2, "both": 4}[report]
            values = (self.data[g][int(r["position"])] & flag) != 0
            require(digest_mask(restore(values)) == r[report + "_mask"], "Different report")
            return int(values.sum()) * (CELLS // g**2)

        return count(256), count(512)


def classify(pair: Pair, total: int = CELLS) -> str:
    """Detect disjoint intervals and those compatible with either pure-phase endpoint."""
    lo, hi = sorted(pair)
    require(0 <= lo <= hi <= total and total > 0, "Invalid counts")
    if 10 * (hi - lo) > total:
        return "conflict"
    if 20 * hi <= total:
        return "empty"
    if 20 * (total - lo) <= total:
        return "full"
    return "interior"


def decide(first: Pair, buy: Callable[[], Pair], rule: str) -> Row:
    """Read the second exposure at most once and keep the forced result if withheld."""
    require(rule in POLICIES, "Unknown endpoint check")
    cause = classify(first)
    ask = (
        rule == "always"
        or (rule == "conflict" and cause == "conflict")
        or (rule == "extended" and cause != "interior")
    )
    last = buy() if ask else first
    check = classify(last)
    issued = check == "interior" if rule == "extended" else check != "conflict"
    return {
        "rule": rule,
        "reason": cause,
        "purchased": int(ask),
        "final_reason": check,
        "issued": int(issued),
        "initial256": first[0],
        "initial512": first[1],
        "final256": last[0],
        "final512": last[1],
    }


def play(e: Row, lib: str, report: str, rule: str, observe: Callable[[str], Pair]) -> Row:
    """Record the exact frame identities paid for under each independent decision."""
    require(
        lib in LIBRARIES and (report == "both" or (lib == "compact" and report == "se")),
        "Unobserved detector readout",
    )
    views = ["bse_low"]

    def purchase() -> Pair:
        """Record a new purchase before reading the requested detector."""
        require(len(views) == 1, "Repeated purchase")
        views.append("se_low")
        return observe(report)

    decision = decide(observe("bse"), purchase, rule)
    return {
        "library": lib,
        "case": e["identifier"],
        "terminal": report,
        "fold": fold(e),
        "views": ";".join(views),
        "ids": ";".join(str(e["views"][v]["file_id"]) for v in views),
        "paid_us": str(price(e, "both" if len(views) == 2 else "low")),
        **decision,
    }


def _extra(e: Row, bank: Ledger, lib: str) -> list[Row]:
    """Apply every rule to the two-grid counts for the substituted training library."""

    def get(name: str) -> Pair:
        """Read the selected BSE or combined count at both resolutions."""
        act = "low" if name == "bse" else "both"
        return bank.count(e, (lib, 256), act), bank.count(e, (lib, 512), act)

    return [play(e, lib, "both", r, get) for r in POLICIES]


def _base(e: Row, original: Observations) -> list[Row]:
    """Test both terminal readings for the original training library."""

    def get(name: str) -> Pair:
        """Fetch both grid counts for a stored reading."""
        return original.get(e, name)

    return [play(e, "compact", name, r, get) for name in ("both", "se") for r in POLICIES]


def run(out: Path, *, extra: bool) -> None:
    """Publish a complete action log before opening a tracing."""
    require(not out.exists(), "Expected fresh output and original plan")

    series = read_json(DATA / "episodes.json")
    if extra:
        changed = Ledger(PRED)
        data = [r for e in series for lib in LIBRARIES[1:] for r in _extra(e, changed, lib)]
        source = PRED
    else:
        original = Observations()
        data = [r for e in series for r in _base(e, original)]
        source = OUTPUT
    require(len(data) == 133 * 8, "Missing observation")
    out.mkdir(parents=True)
    table(out / "actions.csv", data)
    dump(
        out / "sealed.json",
        {
            "input": sha(source / "sealed.json"),
            "extra": extra,
            "actions": sha(out / "actions.csv"),
        },
    )
    print("Endpoint audit schedules", len(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    run(args.out or (EXTRA if args.extra else CONTROL), extra=args.extra)
