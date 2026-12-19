"""Paths, reproducible initialization and model I/O shared by the SEM pipelines."""

import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


BASE = Path(__file__).resolve().parent

DEVICE = (
    "mps"
    if os.environ.get("SEGTRUST_CPU_ONLY") != "1" and torch.backends.mps.is_available()
    else "cpu"
)


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def block(a, b, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


TYPES = ["absent", "exact", "under", "over", "mixed"]

SPLIT = Path(__file__).resolve().parent / "sem_native" / "proposed_split.csv"


@lru_cache(maxsize=1)
def training_pairs():
    with SPLIT.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Empty or ambiguous competition split")
    return frozenset((r["case"], r["batch"]) for r in rows if r["group"] == "train")


def require_training_case(case, batch):
    if (case, batch) not in training_pairs():
        raise ValueError(f"{case} in {batch} is outside the competition training split")


def verify():
    cfg = json.loads((ROOT / "calibration.json").read_text())
    for key in ["quality.joblib", "stack.joblib", "ranker.npy", "folds.json"]:
        if sha(ROOT / key) != cfg["hashes"][key]:
            raise ValueError(f"Model mismatch for {key}")
    # Only training-fold manifests are necessary. No evaluation cases or keys are loaded.
    for k in (0, 1):
        name = f"fold{k}_predictions.json"
        if sha(ROOT / name) != cfg["hashes"][name]:
            raise ValueError(f"Manifest mismatch for {name}")
        for path, digest in json.loads((ROOT / name).read_text())["models"].items():
            if sha(ROOT / path) != digest:
                raise ValueError(f"Model mismatch for {path}")


ROOT = BASE / "segtrust/v3"
DST = ROOT / "interfaces"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(d, path):
    t = path.with_suffix(".partial")
    torch.save(d, t)
    t.replace(path)


def seed(v):
    np.random.seed(v)
    torch.manual_seed(v)
    torch.set_num_threads(4)


LABELS = ["background", "GIS", "lamella", "cracks_holes", "vacuum"]
