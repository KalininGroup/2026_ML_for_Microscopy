"""Generate the three selected synthetic input frames used in the sample."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    available = (1, 3, 5)
    parser.add_argument("--slots", nargs="+", type=int, choices=available, default=available)
    args = parser.parse_args()
    if len(set(args.slots)) != len(args.slots):
        parser.error("Use each frame slot at most once")
    slots = sorted(args.slots)
    field = "synthetic-stripes"
    height, width = 112, 160
    y, x = np.ogrid[:height, :width]
    stripe = 0.42 + 0.19 * np.cos(2 * np.pi * x / 16)
    spot = 0.39 * np.exp(-((x - 120) ** 2 / (2 * 7 ** 2) + (y - 76) ** 2 / (2 * 5 ** 2)))
    reference = stripe + spot
    rng = np.random.default_rng(2026)
    stack = np.clip(reference + rng.normal(0, 0.13, (len(available), height, width)), 0, 1)
    selected = stack[[available.index(slot) for slot in slots]]
    frames = args.output / "frames" / "500v"
    frames.mkdir(parents=True, exist_ok=True)
    np.save(frames / f"{field}.npy", selected.astype(np.float32), allow_pickle=False)
    (args.output / "inputs.json").write_text(json.dumps({
        "cases": {field: [height, width]},
        "settings": {"500v": {"max_frames": len(slots), "beam_cost": 1.0}},
        "max_total_frames": len(slots),
        "frame_ids": {"500v": slots},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
