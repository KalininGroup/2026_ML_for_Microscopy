"""Freeze purchase and reporting decisions before opening any test reference for scoring."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, PAPER, SAMPLES, STARTER, VIEWS, dump, read_json, require, samples, sha
from controller import CAPS, FIXED, LOW, MAIN_CAP, TOLERANCE, decide, dwell, fixed
from decision import TrainingRow, fit_policy
from measure import Cached
from random_control import random_schedules

if TYPE_CHECKING:
    from collections.abc import Callable

    from controller import Report
    from decision import Policy
    from measure import Predictor

sys.path.insert(0, str(STARTER / "src"))
from reliable_sem.core import Dataset, Replay

CFG = read_json(PAPER / "configs/train.json")
PREDICTIONS = PAPER / "runs/pixels-v1"
PLANS = PAPER / "runs/actions-v1"
COST_EPS = 1e-7


class Log:
    """Store unique reported masks and complete histories as a label-free artifact."""

    def __init__(self) -> None:
        """Start a separate ledger for each held-out specimen."""
        self.masks: dict[str, np.ndarray] = {}
        self.records: list[dict[str, Any]] = []

    def append(
        self,
        e: dict[str, Any],
        code: str,
        report: Report,
        *,
        cap: float | None = None,
        assignment: int | None = None,
    ) -> dict[str, Any]:
        """Check the bill against names recorded by the official Replay object."""
        packed = np.packbits(report.mask)
        digest = hashlib.sha256(packed.tobytes()).hexdigest()
        self.masks.setdefault(digest, packed)
        requested = report.requested
        bill = math.fsum(float(e["views"][v]["dwell_s"]) * 1e6 * 1024**2 for v in requested)
        require(
            requested[0] == LOW
            and len(set(requested)) == len(requested)
            and abs(report.cost_proxy - bill) < COST_EPS,
            "Acquisition bill mismatch",
        )
        rec = {
            "roi": e["roi"],
            "specimen": e["specimen"],
            "case": e.get("identifier", e["roi"]),
            "policy": code,
            "incremental_cap": cap,
            "assignment": assignment,
            "requested": list(requested),
            "cost_proxy": report.cost_proxy,
            "accepted": report.accepted,
            "selected": report.selected,
            "prediction_fraction": report.fraction,
            "risk_pp": report.risk_pp,
            "mask": digest,
            "steps": report.steps,
        }
        self.records.append(rec)
        return rec

    def write(self, path: Path) -> None:
        """Save bit-packed masks and a complete decision ledger."""
        np.savez_compressed(
            path / "masks.npz",
            keys=np.array(list(self.masks)),
            bits=np.stack(list(self.masks.values())),
        )
        dump(path / "decisions.json", self.records)


def fold_id(names: set[str]) -> str:
    """Map available specimen names to the corresponding ensemble."""
    code = "".join(str(i) for i, name in enumerate(SAMPLES) if name in names)
    require(samples(code) == names, "Bad training specimen names")
    return code


def calibration(
    dataset: Dataset, train: list[dict[str, Any]], factory: Callable[[str], Predictor]
) -> list[dict[str, Any]]:
    """Construct eight inner out-of-specimen records, opening only training labels."""
    available = {e["specimen"] for e in train}
    require(len(available) == 2 and len(train) == 8, "Expected exactly two training specimens")
    rows = []
    for e in train:
        inner = fold_id(available - {e["specimen"]})
        predict = factory(inner)
        views = {v: predict(dataset.image(e["roi"], v)).features for v in VIEWS}
        truth = float(dataset.label(e["roi"]).mean())
        rows.append(
            {
                "specimen": e["specimen"],
                "inner": inner,
                "roi": e["roi"],
                "truth": truth,
                "views": views,
            }
        )
    return rows


def train_gate(records: list[dict[str, Any]], outer: str) -> Policy:
    """Keep provenance outside the policy and verify its two cross-fitted subgroups."""
    permitted = samples(outer)
    require(
        len({r["roi"] for r in records}) == 8 and {r["specimen"] for r in records} == permitted,
        "Invalid calibration cohort",
    )
    for row in records:
        require(
            samples(row["inner"]) == permitted - {row["specimen"]}
            and row["roi"].startswith(row["specimen"] + "_"),
            "Contaminated calibration row",
        )
    training: list[TrainingRow] = [{"truth": r["truth"], "views": r["views"]} for r in records]
    return fit_policy(training, TOLERANCE)


def official_fold(
    log: Log,
    test: list[dict[str, Any]],
    predict: Predictor,
    rule: Policy,
    loader: Callable[[str, str], np.ndarray],
) -> None:
    """Buy observations in the three prescribed conditions and every exact matched placement."""
    require(
        len(test) == 4 and len({r["specimen"] for r in test}) == 1, "Expected four test regions"
    )
    costs = [dwell(Replay(e, loader)) for e in test]
    for e in test:
        for name in FIXED:
            log.append(e, name, fixed(Replay(e, loader), predict, name))
    for cap in CAPS:
        adaptive = []
        for e in test:
            result = decide(Replay(e, loader), predict, rule, cap)
            adaptive.append(log.append(e, "select", result, cap=cap))
        assignments = random_schedules(costs, tuple(tuple(r["requested"][1:]) for r in adaptive))
        for number, assignment in enumerate(assignments):
            for e, seq, reference in zip(test, assignment, adaptive, strict=True):
                decision = decide(
                    Replay(e, loader), predict, rule, cap, assigned=seq, allow_abstain=False
                )
                copy = log.append(e, "placed", decision, cap=cap, assignment=number)
                if number == 0:
                    require(
                        all(
                            copy[k] == reference[k]
                            for k in (
                                "requested",
                                "prediction_fraction",
                                "mask",
                                "cost_proxy",
                                "selected",
                                "risk_pp",
                            )
                        ),
                        "Identity assignment changed terminal decision",
                    )


def stress_fold(
    log: Log, episodes: list[dict[str, Any]], predict: Predictor, rule: Policy, frames: np.ndarray
) -> None:
    """Extend to unseen conditions on held-out specimens without recalibrating the rule."""
    for e in episodes:

        def retrieve(roi: str, view: str, rec: dict[str, Any] = e) -> np.ndarray:
            """Retrieve the requested frame from the current acquisition group."""
            require(rec["roi"] == roi, "Cross-field lookup")
            return frames[rec["views"][view]["row"]]

        for name in (
            "low",
            "high",
            "secondary",
            "secondary_high",
            "fuse_bse",
            "fuse_low",
            "fuse_all",
        ):
            log.append(e, name, fixed(Replay(e, retrieve), predict, name))
        log.append(e, "select", decide(Replay(e, retrieve), predict, rule, MAIN_CAP), cap=MAIN_CAP)


def check_receipt(root: Path, arm: str, pool: str, fold: str) -> dict[str, Any]:
    """Fail closed if any checkpoint's membership disagrees with the declared training pool."""
    idx = root / f"{arm}-{pool}-train{fold}" / "index.json"
    rec = read_json(idx)
    require(
        len(rec["training"]) == 3
        and [r["seed"] for r in rec["training"]] == CFG["inputs"]["seed_list"],
        "Bad repetitions",
    )
    require(
        all(
            (r["arm"], r["pool"], r["training_specimens"]) == (arm, pool, fold)
            for r in rec["training"]
        ),
        "Bad fit group",
    )
    require(
        not samples(fold).intersection(row["sample"] for row in rec["inputs"]),
        "Train/test overlap",
    )
    require({r["key"] for r in rec["inputs"]} == set(rec["blobs"]), "Bad lookup index")
    return {"index_sha256": sha(idx), "training": rec["training"]}


def run(
    data: Path, cache: Path, output: Path, arm: str, pool: str, *, extended: bool = False
) -> None:
    """Write all challenge decisions for one method without loading test labels in a test fold."""
    begin = time.monotonic()
    dataset = Dataset(data / "starter")
    require(not dataset.synthetic and len(dataset.regions) == 12, "Not the official data")
    output.mkdir(parents=True, exist_ok=False)
    engines: dict[str, Cached] = {}
    receipts = {}
    for fold in ("01", "02", "12", "0", "1", "2"):
        receipts[fold] = check_receipt(cache, arm, pool, fold)
        engines[fold] = Cached(cache, arm, pool, fold)
    if extended:
        frames = np.load(data / "images.npy", mmap_mode="r")
        episodes = read_json(data / "episodes.json")
        require(len(episodes) == 133, "Extension inventory")
    for specimen, train, test in dataset.folds():
        group = fold_id({r["specimen"] for r in train})
        require(
            specimen not in samples(group) and set(SAMPLES) - samples(group) == {specimen},
            "Wrong test specimen",
        )
        inner_rows = calibration(dataset, train, engines.__getitem__)
        rule = train_gate(inner_rows, group)
        fold_path = output / f"train{group}"
        fold_path.mkdir()
        dump(fold_path / "calibration.json", inner_rows)
        log = Log()
        official_fold(log, test, engines[group], rule, dataset.image)
        if extended:
            other = [e for e in episodes if e["specimen"] == specimen and not e["standard"]]
            stress_fold(log, other, engines[group], rule, frames)
        log.write(fold_path)
        print(
            arm,
            pool,
            specimen,
            len(log.records),
            "reports in",
            round(time.monotonic() - begin, 2),
            "s",
            flush=True,
        )
    outputs = {f.relative_to(output).as_posix(): sha(f) for f in output.glob("train*/*")}
    dump(
        output / "manifest.json",
        {
            "arm": arm,
            "pool": pool,
            "extended": extended,
            "caps": CAPS,
            "training": receipts,
            "index": sha(data / "starter/index.json"),
            "outputs": outputs,
            "schema": "decisions-v1",
        },
    )


def main() -> None:
    """Run the exact CPU replay against verified cached model outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--cache", type=Path, default=PREDICTIONS)
    p.add_argument("--out", type=Path, default=PLANS)
    p.add_argument("--arms", nargs="+", default=CFG["arms"], choices=CFG["arms"])
    p.add_argument("--pools", nargs="+", default=CFG["pools"], choices=CFG["pools"])
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    for arm, pool in itertools.product(args.arms, args.pools):
        run(args.data, args.cache, args.out / f"{arm}-{pool}", arm, pool, extended=args.extended)


if __name__ == "__main__":
    main()
