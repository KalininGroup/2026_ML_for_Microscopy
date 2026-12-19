"""Replay each grid, detector schedule and fixed-budget ranking before consulting test labels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, PAPER, SAMPLES, check_files, dump, read_json, require, samples, sha, table
from controller import HIGH, LOW, SE, dwell
from field_replay import Dataset, Replay, calibration, fold_id, train_gate
from measure import key
from observe import check_starter
from scale_map import (
    BASE,
    CELLS,
    CONFIG,
    FINE,
    SEEDS,
    MapBank,
    Surface,
    area_mask,
    difference,
    digest_mask,
    hard,
    interpolate,
    map_name,
    order,
    restore,
    routes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from decision import Policy
    from measure import Estimate, Predictor

Row = dict[str, Any]
MAPS = PAPER / "runs/scale-v1/maps"
GROUP = ("starter", "stress")


class Records:
    """Write each distinct registered mask once, preserving every action and charge."""

    def __init__(self, folder: Path) -> None:
        """Create a new output directory only."""
        self.folder = folder
        self.rows: list[Row] = []
        self.masks: set[str] = set()
        (folder / "masks").mkdir(parents=True, exist_ok=False)

    def store(
        self,
        e: Row,
        stream: Replay,
        name: str,
        mask: np.ndarray | None,
        *,
        fraction: float | None = None,
        seed: int = 0,
        priority: float | None = None,
        tied: bool = False,
    ) -> None:
        """Log an accepted reading and every distinct exposure used to make it."""
        sequence = list(stream.requested)
        require(sequence in ([LOW], [LOW, SE], [LOW, HIGH]), "Unexpected payment")
        bill = math.fsum(float(e["views"][v]["dwell_s"]) * 1e6 * CELLS for v in sequence)
        require(abs(bill - float(stream.cost)) < 1e-7, "Replay invoice differs")
        digest = ""
        if mask is not None:
            require(fraction is None, "One report cannot carry two counts")
            digest = digest_mask(mask)
            fraction = float(mask.mean())
            if digest not in self.masks:
                (self.folder / "masks" / (digest + ".bin")).write_bytes(
                    np.packbits(mask).tobytes()
                )
                self.masks.add(digest)
        if fraction is None or not 0 <= fraction <= 1:
            raise ValueError("Invalid reported area")
        self.rows.append(
            {
                "case": e["identifier"],
                "roi": e["roi"],
                "specimen": e["specimen"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "policy": name,
                "seed": seed,
                "requested": sequence,
                "image_ids": [e["views"][v]["file_id"] for v in sequence],
                "cost_proxy": float(stream.cost),
                "accepted": True,
                "prediction_fraction": fraction,
                "mask": digest,
                "priority": priority,
                "cutoff_tie": tied,
            }
        )


def short_scores(
    image: np.ndarray, bank: MapBank, rule: Policy, prices: dict[str, float]
) -> dict[str, float]:
    """Compute priorities from a paid short BSE image and a training-only risk model."""
    coarse = bank.get(image, BASE, BASE)
    fine = bank.get(image, FINE, FINE)
    evidence = coarse.estimate(image).features
    result = rule.decide({LOW: evidence}, prices, 0.0)
    return {
        **difference(hard(coarse.probability), hard(fine.probability)),
        "risk": float(result["risk_pp"]),
        "sensitivity": evidence["sensitivity_pp"],
    }


def report_fixed(
    record: Records,
    e: Row,
    load: Callable[[str, str], np.ndarray],
    bank: MapBank,
    *,
    crossed: bool,
) -> None:
    """Run label-free schedules for one field, preserving the order of payments."""
    sides = CONFIG["train_sides"] if e["standard"] else (BASE, FINE)
    for schedule in ("low", "both", "long"):
        stream = Replay(e, load)
        initial = stream.request(LOW).image
        second = stream.request(SE).image if schedule == "both" else None
        measured = stream.request(HIGH).image if schedule == "long" else initial
        for side in sides:
            model = bank.get(measured, side, side)
            readings = [model]
            if second is not None:
                readings.append(bank.get(second, side, side))
            if schedule == "low":
                record.store(e, stream, f"mean_{side}", None, fraction=model.area)
            name = f"{schedule}_{side}"
            record.store(e, stream, name, _binary(readings))
            if e["standard"]:
                for index, seed in enumerate(SEEDS):
                    record.store(e, stream, name, _binary(readings, index), seed=seed)
        if schedule != "low":
            continue
        for name, mask in location_controls(initial, bank):
            record.store(e, stream, name, mask)
        if crossed and e["standard"]:
            for train, side, tile in routes():
                if train == side and not tile:
                    continue
                surface = bank.get(initial, train, side, tile)
                name = f"train_{train}_grid_{side}_tile_{tile}"
                record.store(e, stream, name, hard(surface.probability))
                for idx, seed in enumerate(SEEDS):
                    record.store(e, stream, name, hard(surface.fitted[idx]), seed=seed)


def location_controls(image: np.ndarray, bank: MapBank) -> Iterator[tuple[str, np.ndarray]]:
    """Compare two spatial rankings at a count supplied by one and the same map."""
    low = bank.get(image, BASE, BASE)
    value = low.area
    yield "count_256", restore(area_mask(low.probability, value))
    for side in (BASE, FINE):
        scores = bank.get(image, side, side).probability
        yield f"locate_{side}", area_mask(interpolate(scores), value)


def batch(
    record: Records,
    entries: list[Row],
    load: Callable[[str, str], np.ndarray],
    bank: MapBank,
    rule: Policy,
) -> list[Row]:
    """Reveal each initial image before any upgrade. No long view enters the rankings."""
    require(
        len({(e["specimen"], e["sem"], e["voltage"], e["standard"]) for e in entries}) == 1
        and len({e["roi"] for e in entries}) == len(entries)
        and 2 <= len(entries) <= 4,
        "Mixed acquisition panel",
    )
    proposals = []
    for e in entries:
        stream = Replay(e, load)
        low = stream.request(LOW).image
        proposals.append(
            {
                "case": e["identifier"],
                "specimen": e["specimen"],
                "roi": e["roi"],
                "sem": e["sem"],
                "voltage": e["voltage"],
                "image": key(low),
                "initial_us": dwell(stream)[LOW],
                "upgrade_us": dwell(stream)[HIGH],
                **short_scores(low, bank, rule, dwell(stream)),
            }
        )
    standard = entries[0]["standard"]
    counts = CONFIG["gate_budget"] if standard else [round(len(entries) / 2)]
    for k, cue in itertools.product(counts, CONFIG["ranking"]):
        chosen, tied = order(proposals, cue, k)
        streams = {e["roi"]: Replay(e, load) for e in entries}
        first = {roi: s.request(LOW).image for roi, s in streams.items()}
        for entry, proposal in zip(entries, proposals, strict=True):
            roi = entry["roi"]
            stream = streams[roi]
            require(key(first[roi]) == proposal["image"], "The starting crop changed")
            image = stream.request(HIGH).image if roi in chosen else first[roi]
            mask = hard(bank.get(image, BASE, BASE).probability)
            name = f"buy{k}_{cue}" if standard else f"half_{cue}"
            record.store(entry, stream, name, mask, priority=proposal[cue], tied=tied)
    return proposals


def panels(entries: list[Row], *, standard: bool) -> list[list[Row]]:
    """Use complete specimens for starter panels and matched conditions for stress panels."""
    groups: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for e in entries:
        if e["standard"] == standard:
            groups[e["specimen"], e["sem"], e["voltage"]].append(e)
    require(
        len(groups) == (3 if standard else 33)
        and sum(map(len, groups.values())) == (12 if standard else 121)
        and all((4 if standard else 2) <= len(g) <= 4 for g in groups.values()),
        "Panel cohort",
    )
    return [sorted(groups[k], key=lambda e: e["roi"]) for k in sorted(groups)]


def verify_bank(maps: Path, series: list[Row], *, standard: bool, crossed: bool) -> None:
    """Bind model receipts, registered frame IDs and allowed prediction grids to one request."""
    spec = read_json(maps / "complete.json")
    outputs = spec["outputs"]
    folds = CONFIG["folds"] + CONFIG["calibration_folds"]
    keys = {"request.json", *(f + "/index.json" for f in folds)}
    require(
        set(outputs) in (keys, keys | {"latency.csv"}),
        "Missing prediction index",
    )
    check_files(maps, outputs, set(outputs))
    job = read_json(maps / "request.json")
    require(standard or not job["starter_only"], "Missing repeated acquisitions")
    fits = job["training"]
    expected = {
        (f, t, i)
        for f in folds
        for t in (CONFIG["train_sides"] if len(f) == 2 else [BASE])
        for i in SEEDS
    }
    require(
        len(fits) == len(expected)
        and {(r["train"], r["side"], r["seed"]) for r in fits} == expected
        and len({r["checkpoint_sha256"] for r in fits}) == len(fits)
        and all(r["images"] == len(r["train"]) * 16 for r in fits)
        and all(
            len({r["schedule_sha256"] for r in fits if (r["train"], r["seed"]) == (f, i)}) == 1
            for f, i in itertools.product(folds, SEEDS)
        ),
        "Training inventory mismatch",
    )
    episodes = {e["identifier"]: e for e in series}
    count = 0
    for fold in folds:
        index = read_json(maps / fold / "index.json")
        require(
            index["request"] == outputs["request.json"] and index["fold"] == fold,
            "Unlinked predictions",
        )
        offered = set()
        for filename, r in index["entries"].items():
            e = episodes[r["case"]]
            require(
                e["specimen"] == r["specimen"]
                and e["specimen"] not in samples(fold)
                and e["standard"] == r["starter"]
                and r["fold"] == fold
                and e["views"][r["view"]]["file_id"] == r["file_id"]
                and filename == map_name(r["image"], r["train"], r["grid"], r["tile"]),
                "Bad frame or training overlap",
            )
            offered.add((r["case"], r["view"], r["train"], r["grid"], r["tile"]))
        needed: set[tuple[str, str, int, int, int]] = set()
        for e in series:
            if e["specimen"] in samples(fold):
                continue
            case = e["identifier"]
            if len(fold) == 1:
                if e["standard"]:
                    needed.update((case, v, BASE, BASE, 0) for v in e["views"])
            elif e["standard"] == standard:
                sides = CONFIG["train_sides"] if standard else (BASE, FINE)
                needed.update((case, v, t, t, 0) for t in sides for v in (LOW, SE, HIGH))
                if standard and crossed:
                    needed.update((case, LOW, t, g, b) for t, g, b in routes())
        require(
            needed <= offered and len(offered) == index["count"] == len(index["entries"]),
            "Incomplete response inventory",
        )
        count += len(offered)
    require(count == spec["count"], "Map count mismatch")


def execute(maps: Path, folder: Path, *, standard: bool, crossed: bool) -> None:
    """Seal the exposure trace and masks before scoring, including exact training membership."""
    require(not folder.exists(), "Use a fresh replay folder")
    check_starter()
    ds = Dataset(DATA / "starter")
    series = read_json(DATA / "episodes.json")
    verify_bank(maps, series, standard=standard, crossed=crossed)
    groups = panels(series, standard=standard)
    selections = {entry["roi"]: entry for entry in series if entry["standard"]}
    for e in ds.regions:
        q = selections[e["roi"]]
        require(
            e["specimen"] == q["specimen"]
            and e["crop_yxhw"] == q["crop_yxhw"]
            and all(
                all(x[tag] == q["views"][v][tag] for tag in ("file_id", "dwell_s"))
                for v, x in e["views"].items()
            ),
            "Mismatched starter",
        )
    images = None
    if not standard:
        images = np.load(DATA / "images.npy", mmap_mode="r")
    book = Records(folder)
    calibration_rows = {}
    all_proposals = []
    inner_banks = {f: MapBank(maps / f, f) for f in CONFIG["calibration_folds"]}
    for specimen, train, test in ds.folds():
        outer = fold_id({e["specimen"] for e in train})
        require(
            len(test) == 4 and outer == fold_id(set(SAMPLES) - {specimen}) and len(train) == 8,
            "Bad outer split",
        )
        bank = MapBank(maps / outer, outer)
        cal = calibration(ds, train, lambda f: _predictor(inner_banks[f]))
        calibration_rows[outer] = cal
        rule = train_gate(cal, outer)
        for panel in groups:
            if panel[0]["specimen"] != specimen:
                continue
            load = ds.image if standard else _loader(panel, images)
            all_proposals.extend(batch(book, panel, load, bank, rule))
            for e in panel:
                report_fixed(book, e, load, bank, crossed=crossed)
    table(folder / "priorities.csv", all_proposals)
    dump(folder / "reports.json", book.rows)
    dump(folder / "calibration.json", calibration_rows)
    dump(
        folder / "sealed.json",
        {
            "cohort": "starter" if standard else "stress",
            "crossed": standard and crossed,
            "maps": sha(maps / "complete.json"),
            "n": len(book.rows),
            "masks": len(book.masks),
            "outputs": {
                f: sha(folder / f) for f in ("priorities.csv", "reports.json", "calibration.json")
            },
            "mask_index": hashlib.sha256("\n".join(sorted(book.masks)).encode()).hexdigest(),
        },
    )
    print("Sealed", len(book.rows), "reports on", len(all_proposals), "cases.", flush=True)


def _binary(readings: list[Surface], index: int | None = None) -> np.ndarray:
    """Threshold an ensemble or one fixed seed, after any paired sensor average."""
    arrays = [r.probability if index is None else r.fitted[index] for r in readings]
    return hard(arrays[0], arrays[1] if len(arrays) > 1 else None)


def _loader(entries: list[Row], images: np.ndarray | None) -> Callable[[str, str], np.ndarray]:
    """Restrict the stress replay loader to the current panel's observation inventory."""
    if images is None:
        raise ValueError("Stress images unavailable")
    lookup = {e["roi"]: e for e in entries}

    def load(roi: str, view: str) -> np.ndarray:
        """Read a single crop requested through the metered interface."""
        return images[lookup[roi]["views"][view]["row"]]

    return load


def _predictor(bank: MapBank) -> Predictor:
    """Give the historical risk estimator only its own fold's paid 256 predictions."""

    def predict(image: np.ndarray) -> Estimate:
        """Reproduce the original summary of three individual weights."""
        return bank.get(image, BASE, BASE).estimate(image)

    return predict


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--maps", type=Path, default=MAPS)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cohort", choices=GROUP, default="starter")
    cli.add_argument("--matched-only", action="store_true")
    args = cli.parse_args()
    execute(args.maps, args.out, standard=args.cohort == "starter", crossed=not args.matched_only)
