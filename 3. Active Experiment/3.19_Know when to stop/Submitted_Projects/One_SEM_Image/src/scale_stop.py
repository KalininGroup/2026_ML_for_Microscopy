"""Replay a one-field disagreement rule using two readings of one paid SEM image."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, dump, read_json, require, sha, table
from controller import LOW, SE
from field_replay import Dataset, Replay, fold_id
from observe import check_starter
from scale_map import BASE, CELLS, FINE, TOLERANCE, MapBank, hard
from scale_replay import MAPS, _loader, panels, verify_bank

if TYPE_CHECKING:
    from collections.abc import Callable

Row = dict[str, Any]
ACTIONS = ("conflict", "first", "both")


def reading(a: float, b: float) -> tuple[float, float]:
    """Return a midpoint fraction and its maximum distance in points to the two inputs.

    This distance describes disagreement. Both inputs may share the same bias.
    """
    require(0 <= a <= 1 and 0 <= b <= 1, "Invalid fraction")
    return (a + b) / 2, 50 * abs(a - b)


def estimate(bank: MapBank, first: np.ndarray, second: np.ndarray | None = None) -> Row:
    """Only observations already received from the meter can enter either reading."""
    values = []
    for side in (BASE, FINE):
        p = bank.get(first, side, side).probability
        q = None if second is None else bank.get(second, side, side).probability
        values.append(float(hard(p, q).mean()))
    midpoint, radius = reading(*values)
    return {"a": values[0], "b": values[1], "midpoint": midpoint, "radius_pp": radius}


def decide(stream: Replay, bank: MapBank, action: str = "conflict") -> Row:
    """Take a paid reading, optionally request short SE, then accept or abstain.

    Args:
        stream: An unused metered replay. No specimen or label is passed to the rule.
        bank: Probabilities from the correct outer training group, indexed by image bytes.
        action: The individual policy, or the unconditional first and both controls.

    Returns:
        The input percentages as fractions, disagreement scores in percentage points,
        the complete invoice, forced reading and final reporting decision.
    """
    require(action in ACTIONS and not stream.requested, "Use an unobserved field and known action")
    low = stream.request(LOW).image
    start = estimate(bank, low)
    purchase = action == "both" or (action == "conflict" and start["radius_pp"] > TOLERANCE)
    end = estimate(bank, low, stream.request(SE).image) if purchase else start
    return {
        "policy": action,
        "before": start,
        "after": end,
        "accepted": end["radius_pp"] <= TOLERANCE,
        "requested": list(stream.requested),
        "cost_proxy": float(stream.cost),
        "purchase": purchase,
        "prediction_fraction": end["midpoint"],
    }


def run(maps: Path, folder: Path, *, standard: bool) -> None:
    """Record the individual and two fixed policies without reading references."""
    require(not folder.exists(), "Use a fresh output")
    check_starter()
    series = read_json(DATA / "episodes.json")
    verify_bank(maps, series, standard=standard, crossed=False)
    ds = Dataset(DATA / "starter")
    frames = None
    if not standard:
        frames = np.load(DATA / "images.npy", mmap_mode="r")
    trial = []
    decisions = []
    regions = panels(series, standard=standard)
    for specimen, train, test in ds.folds():
        code = fold_id({e["specimen"] for e in train})
        bank = MapBank(maps / code, code)
        held = {e["roi"] for e in test}
        for panel in regions:
            if panel[0]["specimen"] != specimen:
                continue
            load: Callable[[str, str], np.ndarray] = (
                ds.image if standard else _loader(panel, frames)
            )
            for e in panel:
                require(e["roi"] in held and e["specimen"] == specimen, "Wrong split")
                for name in ACTIONS:
                    action = decide(Replay(e, load), bank, name)
                    seq = action["requested"]
                    expected = math.fsum(
                        float(e["views"][v]["dwell_s"]) * 1e6 * CELLS for v in seq
                    )
                    require(abs(expected - action["cost_proxy"]) < 1e-7, "Payment mismatch")
                    row = {
                        "case": e["identifier"],
                        "fold": code,
                        "roi": e["roi"],
                        "specimen": specimen,
                        "sem": e["sem"],
                        "voltage": e["voltage"],
                        "image_ids": [e["views"][v]["file_id"] for v in seq],
                        **action,
                    }
                    trial.append(row)
                    decisions.append(
                        {
                            **{
                                k: row[k]
                                for k in (
                                    "case",
                                    "fold",
                                    "roi",
                                    "specimen",
                                    "sem",
                                    "voltage",
                                    "policy",
                                )
                            },
                            **{f"first_{k}": v for k, v in action["before"].items()},
                            "decision": "buy short SE" if action["purchase"] else "no purchase",
                            **{f"final_{k}": v for k, v in action["after"].items()},
                            "action": "accept" if action["accepted"] else "abstain",
                            "views": "+".join(seq),
                            "mean_us": expected / CELLS,
                            "cost_proxy": action["cost_proxy"],
                            "image_ids": "+".join(map(str, row["image_ids"])),
                        }
                    )
    require(
        len(trial)
        == len({(r["case"], r["policy"]) for r in trial})
        == 3 * (12 if standard else 121),
        "Missing field decision",
    )
    folder.mkdir(parents=True, exist_ok=False)
    dump(folder / "reports.json", trial)
    table(folder / "decisions.csv", decisions)
    dump(
        folder / "sealed.json",
        {
            "cohort": "starter" if standard else "stress",
            "bank": sha(maps / "complete.json"),
            "episodes": sha(DATA / "episodes.json"),
            "outputs": {f: sha(folder / f) for f in ("reports.json", "decisions.csv")},
        },
    )
    print(len(trial), "sealed one-field schedules", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--maps", type=Path, default=MAPS)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cohort", choices=("starter", "stress"), default="starter")
    opts = cli.parse_args()
    run(opts.maps, opts.out, standard=opts.cohort == "starter")
