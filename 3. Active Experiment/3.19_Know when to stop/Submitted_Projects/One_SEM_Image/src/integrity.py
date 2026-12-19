"""Match recorded acquisitions and model folds to the starter evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from common import FOLDS, VIEWS, read_json, require
from field_replay import CAPS, CFG, check_receipt
from measure import key

if TYPE_CHECKING:
    from pathlib import Path


def references(data: Path, dataset: Any) -> dict[str, np.ndarray]:
    """Match the crop, tracing, view IDs and prices within each starter field."""
    masks = np.load(data / "masks.npy", mmap_mode="r")
    groups = {e["roi"]: e for e in read_json(data / "episodes.json") if e["standard"]}
    require(
        len(groups) == len(dataset.regions) == 12 and not dataset.synthetic,
        "Expected public starter",
    )
    result = {}
    for region in dataset.regions:
        roi = region["roi"]
        e = groups[roi]
        require(
            e["specimen"] == region["specimen"]
            and region["crop_yxhw"] == e["crop_yxhw"]
            and set(region["views"]) == set(VIEWS),
            "Changed test field",
        )
        for view, item in region["views"].items():
            require(
                all(item[k] == e["views"][view][k] for k in ("file_id", "dwell_s")),
                "Changed view or price",
            )
        observed = dataset.label(roi)
        require(
            observed.dtype == np.bool_ and np.array_equal(observed, masks[e["stack"]]),
            "Scoring mask does not match reference tracing",
        )
        observed.setflags(write=False)
        result[roi] = observed
    return result


def verify_identity(manifest: dict[str, Any], arm: str, pool: str, gate: str, cache: Path) -> None:
    """Check all six exact input caches, source rule and expected artifact names."""
    require(
        arm in CFG["arms"] and pool in CFG["pools"] and gate in ("gain", "subset"),
        "Undeclared comparison",
    )
    require(
        (manifest["arm"], manifest["pool"]) == (arm, pool) and manifest["caps"] == list(CAPS),
        "Wrong arm, pool or budget",
    )
    if gate == "subset":
        require(
            manifest.get("rule") == "subset radius",
            "Wrong subset rule",
        )
    else:
        require("rule" not in manifest and "rule_sha256" not in manifest, "Wrong rule")
    recipes = "sources.json" if gate == "subset" else "calibration.json"
    outputs = {
        f"train{group}/{name}"
        for group in FOLDS
        if len(group) == 2
        for name in (recipes, "masks.npz", "decisions.json")
    }
    require(set(manifest["outputs"]) == outputs, "Incomplete artifacts")
    require(set(manifest["training"]) == set(FOLDS), "Missing cache receipts")
    for fold in FOLDS:
        require(
            check_receipt(cache, arm, pool, fold) == manifest["training"][fold],
            "Cache receipt changed",
        )


def check_frames(cache: Path, dataset: Any, arm: str, pool: str) -> None:
    """Check every raw starter input byte against its inference record in every fold."""
    actual = {
        e["views"][k]["file_id"]: key(dataset.image(e["roi"], k))
        for e in dataset.regions
        for k in VIEWS
    }
    require(len(actual) == 48, "Unexpected starter IDs")
    for fold in FOLDS:
        index = read_json(cache / f"{arm}-{pool}-train{fold}" / "index.json")
        raw = [r for r in index["inputs"] if r["official"] and r["variant"] == "raw"]
        require(
            len(raw) == (3 - len(fold)) * 16 and all(r["key"] == actual[r["id"]] for r in raw),
            "Changed starter pixels",
        )
