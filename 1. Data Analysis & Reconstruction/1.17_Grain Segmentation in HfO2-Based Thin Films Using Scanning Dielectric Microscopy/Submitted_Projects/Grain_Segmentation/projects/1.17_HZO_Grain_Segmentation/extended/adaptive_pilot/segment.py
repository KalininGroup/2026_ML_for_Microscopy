"""Apply a frozen pilot rule to a new uncalibrated image in a matching domain."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from adaptive import infer
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=["SEM", "RG"])
    parser.add_argument("image", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    blob = (root / "locked.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != (root / "lock.sha256").read_text().strip():
        raise ValueError("Rule checksum mismatch")
    rules = json.loads(blob)
    for name in ["adaptive.py", "run.py", "PLAN.md", "prepare.py", "fields.csv"]:
        if (
            hashlib.sha256((root / name).read_bytes()).hexdigest()
            != rules["hashes"][name]
        ):
            raise ValueError("Changed pilot input: " + name)
    with Image.open(args.image) as image:
        if image.mode not in ["L", "RGB", "RGBA"] or min(image.size) < 64:
            raise ValueError("Expected an 8-bit image with both dimensions >=64 px")
        im = np.asarray(image.convert("L"))
    labels, setting, features = infer(im, json.loads(blob)[args.domain])
    args.destination.mkdir(parents=True, exist_ok=False)
    np.save(args.destination / "labels.npy", labels)
    report = {k: v if np.isfinite(v) else None for k, v in features.items()}
    report["setting"] = setting
    (args.destination / "features.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
