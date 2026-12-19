"""Generate all diameter estimates from the public reactor log alone.
The optional fit step selects a global pair on the 33 training scores only.
Use Python 3.11+ with NumPy and a separate, unchanged local organizer kit.
"""
import argparse
import math
from pathlib import Path
import re
from statistics import NormalDist
import subprocess
import sys
import tempfile

import numpy as np

Z = [NormalDist().inv_cdf((i + 0.5) / 1000) for i in range(1000)]
FROZEN = (0.8, 0.22)


def predict(line, multiplier, spread):
    if not line.startswith("# reactor:") or "\n" in line:
        raise ValueError("Expected a single reactor log line")
    catalyst = float(re.search(r"catalyst_nm = ([0-9.]+)", line)[1])
    return [max(0.4, multiplier * catalyst * math.exp(spread * z)) for z in Z]


def estimates(root, split, pair):
    n = {"train": 33, "eval": 25}[split]
    result = {}
    for i in range(1, n + 1):
        with (root / split / f"S{i}.toml").open() as f:
            result[f"S{i}"] = predict(f.readline().strip(), *pair)
    return result


def select(root):
    # Only the published scorer reads the rest of the training recipe.
    # No evaluation feedback participates in selection.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.npz"

        def loss(pair):
            np.savez(path, **estimates(root, "train", pair))
            text = subprocess.check_output(
                [sys.executable, "-B", root / "score.py", path, root / "train"], text=True
            )
            value = float(re.search(r"^mean ([0-9.]+)$", text, re.M)[1])
            print(pair, value)
            return value

        grid = [(m, s) for m in (1.0, 0.9, 0.8, 0.7) for s in (0.22, 0.32, 0.42)]
        return min(grid, key=loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-training", action="store_true")
    args = parser.parse_args()
    if args.check_training and select(args.kit) != FROZEN:
        raise ValueError("Training winner changed. Check input and scorer revisions.")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, pair in [("prior", (1.0, 0.22)), ("scaled", FROZEN)]:
        path = args.output / f"{name}.npz"
        np.savez(path, **estimates(args.kit, "eval", pair))
        print(name, flush=True)
        subprocess.run([sys.executable, "-B", args.kit / "score.py", path, args.kit / "eval"], check=True)
