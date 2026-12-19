"""Replay each instrument and item decision using only paid measurements."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, dump, read_csv, read_json, require, samples, sha, table
from controller import HIGH, LOW, SE
from field_replay import Dataset, Replay
from scale_forecast import ROUTES, Donor, choose, one_image, variation
from scale_map import CELLS, MapBank, digest_mask, hard
from scale_replay import verify_bank
from scale_transfer import BASE, FOLDS, RUN, calibration, signatures

Row = dict[str, Any]


def measure(
    stream: Any,
    bank: Any,
    fields: dict[str, list[Donor]],
    *,
    rule: str | None = None,
    panel: str | None = None,
) -> tuple[str, str, float]:
    """Choose one schedule and return the exact mask digest and measured fraction.

    A single-image policy receives the first frame and prices only. A fixed
    instrument choice can be specified from an independently scheduled panel.
    """
    require((rule is None) != (panel is None), "Specify exactly one decision")
    first = stream.request(LOW).image
    if rule is not None:
        estimated, _ = one_image(fields, variation(first), rule)
        costs = {
            k: sum(float(stream.available[v]) * 1e6 for v in recipe)
            for k, recipe in ROUTES.items()
        }
        option = choose(estimated, costs)
    else:
        require(panel in ROUTES, "Unknown instrument choice")
        option = str(panel)
    if option == "long":
        mask = hard(bank.get(stream.request(HIGH).image, 512, 512).probability)
    else:
        initial = bank.get(first, 512, 512).probability
        extra = (
            bank.get(stream.request(SE).image, 512, 512).probability if option == "both" else None
        )
        mask = hard(initial, extra)
    require(tuple(stream.requested) == ROUTES[option], "Observation request mismatch")
    return option, digest_mask(mask), float(mask.mean())


def run(out: Path, root: Path, base: Path, *, starter_only: bool) -> None:
    """Compare every reading and bill with the independently sealed full schedules."""
    require(not out.exists(), "Choose a fresh output")
    bank = root / "bank"
    plans = root / "transfer"
    series = read_json(DATA / "episodes.json")
    source = {e["identifier"]: e for e in series}
    maps = base / "maps"
    verify_bank(maps, series, standard=True, crossed=False)
    images = None
    if not starter_only:
        images = np.load(DATA / "images.npy", mmap_mode="r")
        verify_bank(maps, series, standard=False, crossed=False)
    dataset = Dataset(DATA / "starter")
    signal = signatures(bank / "signal.csv", source)
    orders = read_csv(plans / "orders.csv")
    observations = []
    for fold in FOLDS:
        reader = MapBank(maps / fold, fold)
        fields, _ = calibration(fold, bank, source, signal, dataset)
        for action in orders:
            e = source[action["case"]]
            if action["fold"] != fold or (starter_only and not e["standard"]):
                continue
            require(e["specimen"] not in samples(fold), "Wrong target")

            def load(roi: str, view: str, *, entry: Row = e) -> np.ndarray:
                """Open only the array associated with an actual instrument request."""
                require(roi == entry["roi"], "Another field")
                if entry["standard"]:
                    return np.asarray(dataset.image(roi, view))
                if images is None:
                    raise ValueError("No extended archive")
                return np.asarray(images[entry["views"][view]["row"]])

            stream = Replay(e, load)
            by_field = action["design"] == "individual"
            chosen, digest, area = measure(
                stream,
                reader,
                fields,
                rule=action["rule"] if by_field else None,
                panel=None if by_field else action["option"],
            )
            require(
                chosen == action["option"]
                and abs(stream.cost / CELLS - float(action["invoice_us"])) < 1e-10,
                "Unreproducible choice",
            )
            observations.append(
                {
                    "fold": fold,
                    "case": action["case"],
                    "set": action["set"],
                    "rule": action["rule"],
                    "design": action["design"],
                    "option": chosen,
                    "mask": digest,
                    "area": area,
                    "cost_proxy": stream.cost,
                    "requested": ";".join(stream.requested),
                }
            )
        reader.lookup.cache_clear()
    require(len(observations) == (60 if starter_only else 627), "Missing observations")
    reported = {}
    for cohort in ["starter"] if starter_only else ["starter", "stress"]:
        ledger = base / ("ledger-" + cohort)

        for r in read_json(ledger / "reports.json"):
            if r["seed"] == 0 and r["policy"] in {f"{a}_512" for a in ROUTES}:
                reported[r["case"], r["policy"]] = r
    for result in observations:
        ref = reported[result["case"], result["option"] + "_512"]
        require(
            result["mask"] == ref["mask"]
            and result["area"] == ref["prediction_fraction"]
            and result["cost_proxy"] == ref["cost_proxy"]
            and result["requested"] == ";".join(ref["requested"]),
            "Live mask or invoice differs",
        )
    out.mkdir(parents=True)
    table(out / "observations.csv", observations)
    dump(
        out / "verified.json",
        {
            "count": len(observations),
            "starter_only": starter_only,
            "source": sha(Path(__file__)),
            "choices": sha(plans / "sealed.json"),
            "outputs": {"observations.csv": sha(out / "observations.csv")},
        },
    )
    print(len(observations), "identical online decisions, masks, areas and bills")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=RUN)
    cli.add_argument("--base", type=Path, default=BASE)
    cli.add_argument("--starter-only", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.out, args.root, args.base, starter_only=args.starter_only)
