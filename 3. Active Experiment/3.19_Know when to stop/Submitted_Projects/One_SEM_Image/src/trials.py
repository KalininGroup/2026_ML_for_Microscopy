"""Check specimen membership, training schedules and recorded optimisation steps."""

from __future__ import annotations

import argparse
import itertools
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from common import DATA, FOLDS, PAPER, read_csv, read_json, require, sha, table, training_rows
from fit import CONFIG, VERSION, schedule

TRIALS = PAPER / "runs/v1"
CFG = read_json(CONFIG)
SEEDS = CFG["inputs"]["seed_list"]


@lru_cache(maxsize=1)
def pins() -> dict[str, str]:
    """Record the training recipe for a new run."""
    return {"config": sha(CONFIG)}


def strict_pins() -> dict[str, str]:
    """Record the two switches used for deterministic training."""
    return {"deterministic": "True", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def directory(run: Path, arm: str, pool: str, fold: str, seed: int) -> Path:
    """Identify a fit under the designated root."""
    require(
        arm in CFG["arms"] and pool in CFG["pools"] and fold in FOLDS and seed in SEEDS,
        "Invalid run",
    )
    return run / f"{arm}-{pool}-train{fold}-s{seed}"


def verify(run: Path, arm: str, pool: str, fold: str, seed: int) -> dict[str, Any]:
    """Match each fit to the requested images, model, optimiser and schedule."""
    path = directory(run, arm, pool, fold, seed)
    doc = read_json(path / "complete.json")
    rows = training_rows(read_csv(DATA / "inventory.csv"), fold, pool)
    stable = run / "strict-input.json"
    if stable.is_file():
        observed = read_json(stable)
        require(
            arm == "aloe_pair" and all(observed[k] == v for k, v in strict_pins().items()),
            "Bad numeric variant",
        )
    expected = {
        "schema": VERSION,
        "arm": arm,
        "pool": pool,
        "fold": fold,
        "seed": seed,
        "train_ids": [int(r["image_id"]) for r in rows],
        "encoder_sha256": CFG["initial"][arm.split("_", maxsplit=1)[0]]["sha256"],
        "smoke_steps": 0,
    }
    require(
        all(doc["trial"][k] == v for k, v in expected.items())
        and doc["initial_lr"] == CFG["optimizer"],
        f"Training provenance drift: {path.name}",
    )
    outputs = doc["outputs"]
    require(
        set(outputs) == {"train.csv", "schedule.npy", "weights.safetensors"}
        and (path / "weights.safetensors").is_file(),
        f"Bad checkpoint: {path.name}",
    )
    opt = CFG["optimizer"]
    inputs = CFG["inputs"]
    groups = sorted({int(r["stack"]) for r in rows})
    training_map = [groups.index(int(r["stack"])) for r in rows]
    draws = schedule(
        training_map, opt["updates"], inputs["fields_per_update"], inputs["views_per_field"], seed
    )
    saved = np.load(path / "schedule.npy", allow_pickle=False)
    require(
        np.array_equal(draws, saved) and set(saved[:, :, 2:].flatten()) == set(range(len(rows))),
        "Invalid training schedule",
    )
    require((np.asarray(training_map)[draws[:, :, 2:]] == draws[:, :, :1]).all(), "Field mismatch")
    history = read_csv(path / "train.csv")
    stats = np.asarray([[float(r[k]) for k in ("loss", "grad_norm", "factor")] for r in history])
    require(
        [int(r["step"]) for r in history] == list(range(1, 1 + opt["updates"]))
        and np.isfinite(stats).all()
        and (stats[:, 0] >= 0).all(),
        "Training status",
    )
    return {
        "arm": arm,
        "pool": pool,
        "training_specimens": fold,
        "seed": seed,
        "images": len(rows),
        "fields": len(groups),
        "updates": len(history),
        "first_loss": stats[0, 0],
        "last_loss": stats[-1, 0],
        "fit_seconds": doc["fit_seconds"],
        "peak_allocated": doc["peak_allocated"],
        "device": doc["device"],
        "sha_schedule": outputs["schedule.npy"],
        "sha_weights": outputs["weights.safetensors"],
        "sha_record": sha(path / "complete.json"),
    }


def main() -> None:
    """Audit the final paired grid without requiring a GPU."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path, default=TRIALS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "Refuse to replace an audit")
    rows = []
    for pool, fold, seed in itertools.product(CFG["pools"], FOLDS, SEEDS):
        matched = [verify(args.trials, arm, pool, fold, seed) for arm in CFG["arms"]]
        require(len({r["sha_schedule"] for r in matched}) == 1, "Models used different schedules")
        rows.extend(matched)
    require(len({r["sha_weights"] for r in rows}) == len(rows), "Unexpected shared weights")
    table(args.out, rows)
    print(f"{len(rows)} fits. Verified membership, schedules and outputs. {sha(args.out)}")


if __name__ == "__main__":
    main()
