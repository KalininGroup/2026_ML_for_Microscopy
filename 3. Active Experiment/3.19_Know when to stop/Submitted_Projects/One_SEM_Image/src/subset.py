"""Measure sensitivity to dropping either training specimen on each revealed crop."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from common import DATA, PAPER, SAMPLES, dump, require, sha
from controller import CAPS, HIGH, LOW, SE, SH, TOLERANCE
from decision import Policy
from field_replay import (
    CFG,
    PREDICTIONS,
    Dataset,
    Log,
    check_receipt,
    fold_id,
    official_fold,
)
from measure import Cached, Estimate

if TYPE_CHECKING:
    from collections.abc import Mapping

    from measure import Predictor

EXTRA = PAPER / "runs/subset-v1"


@dataclass(frozen=True)
class SubsetEstimate(Estimate):
    """Add the single-source reports to the original measurement."""

    first: float
    second: float

    @property
    def features(self) -> dict[str, float]:
        """The radius is the maximum change over all nonempty training subsets."""
        result = super().features
        p = result["fraction"]
        result.update(
            first=self.first,
            second=self.second,
            radius_pp=100.0 * max(abs(p - self.first), abs(p - self.second)),
        )
        return result


@dataclass
class SourceModels:
    """Three fits trained entirely within a single outer training pool."""

    joint: Predictor
    first: Predictor
    second: Predictor

    def __call__(self, image: np.ndarray) -> Estimate:
        """Apply every estimator to the same revealed pixels, never to a future view."""
        result = self.joint(image)
        # A floating-point image is used only for the separate, fixed smoothing comparator.
        if image.dtype == np.float32:
            return result
        return SubsetEstimate(
            result.probability,
            result.members,
            result.contrast,
            float(self.first(image).mask.mean()),
            float(self.second(image).mask.mean()),
        )


class RadiusPolicy(Policy):
    """Report a stable pooled mask, otherwise buy another view at a fixed priority."""

    def __init__(self) -> None:
        """No fitted decision parameters are required for this sensitivity rule."""
        super().__init__({}, TOLERANCE)

    def decide(
        self,
        seen: Mapping[str, Mapping[str, float]],
        costs: Mapping[str, float],
        budget: float,
        allow_abstain: bool = True,  # noqa: FBT001, FBT002 - match the controller protocol
    ) -> dict[str, str | float]:
        """Use only the largest held-in training-specimen effect on each purchased view."""
        require(
            LOW in seen and budget >= 0, "Initial observation and a nonnegative budget required"
        )
        choice = min(seen, key=lambda k: seen[k]["radius_pp"])
        shift = seen[choice]["radius_pp"]
        require(0 <= shift <= 100, "Invalid specimen sensitivity")
        action = "accept"
        reason = "stable across the available training subsets"
        if shift > TOLERANCE:
            action = next(
                (v for v in (SE, HIGH, SH) if v not in seen and costs[v] <= budget + 1e-12),
                "abstain" if allow_abstain else "accept",
            )
            reason = "training-subset shift exceeds tolerance"
        return {
            "action": action,
            "selected": choice,
            "fraction": seen[choice]["fraction"],
            "risk_pp": shift,
            "reason": reason,
        }


def run(data: Path, cache: Path, output: Path, arm: str, pool: str) -> None:
    """Freeze the secondary rule before scoring and reuse the exact placement design."""
    dataset = Dataset(data / "starter")
    require(not dataset.synthetic and len(dataset.regions) == 12, "Not the official data")
    output.mkdir(parents=True, exist_ok=False)
    engines = {}
    receipts = {}
    for fold in ("01", "02", "12", "0", "1", "2"):
        receipts[fold] = check_receipt(cache, arm, pool, fold)
        engines[fold] = Cached(cache, arm, pool, fold)
    for specimen, train, test in dataset.folds():
        group = fold_id({r["specimen"] for r in train})
        require(
            specimen in SAMPLES and str(SAMPLES.index(specimen)) not in group and len(group) == 2,
            "Training IDs",
        )
        folder = output / f"train{group}"
        folder.mkdir()
        sources = SourceModels(engines[group], engines[group[0]], engines[group[1]])
        dump(
            folder / "sources.json",
            {
                "joint": group,
                "first": group[0],
                "second": group[1],
                "calibration": "no fitted gate",
            },
        )
        log = Log()
        official_fold(log, test, sources, RadiusPolicy(), dataset.image)
        log.write(folder)
    outputs = {f.relative_to(output).as_posix(): sha(f) for f in output.glob("train*/*")}
    dump(
        output / "manifest.json",
        {
            "arm": arm,
            "pool": pool,
            "extended": False,
            "caps": CAPS,
            "training": receipts,
            "index": sha(data / "starter/index.json"),
            "outputs": outputs,
            "schema": "decisions-v1",
            "rule": "subset radius",
        },
    )
    print("Subset sensitivity", arm, pool, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=PREDICTIONS)
    parser.add_argument("--out", type=Path, default=EXTRA)
    parser.add_argument("--arms", nargs="+", default=CFG["arms"], choices=CFG["arms"])
    parser.add_argument("--pools", nargs="+", default=CFG["pools"], choices=CFG["pools"])
    args = parser.parse_args()
    for arm, pool in itertools.product(args.arms, args.pools):
        run(args.data, args.cache, args.out / f"{arm}-{pool}", arm, pool)
