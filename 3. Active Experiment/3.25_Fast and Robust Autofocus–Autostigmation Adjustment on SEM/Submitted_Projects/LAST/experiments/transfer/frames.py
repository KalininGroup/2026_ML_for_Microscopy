"""Generate memory-mapped development frames for the CNN pair-jump experiment."""

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
from sem_fastgym.simulator import SEMSimulator

from last.setup import verify_installed_source

from ..groups import GROUPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "destination",
        type=Path,
        help="New frames-npy directory in experiment scratch space",
    )
    args = parser.parse_args()
    verify_installed_source()
    cv2.setNumThreads(1)
    args.destination.mkdir()
    for volume in sorted(sum(GROUPS.values(), [])):
        simulator = SEMSimulator(
            args.dataset, volume_id=volume, open_world_margin=2, seed=17
        )
        simulator.reset(volume_id=volume, start=(0, 0, 0), seed=17)
        half = simulator._get_grid_images(volume).half
        positions = list(
            itertools.product(*(range(-width - 2, width + 3) for width in half))
        )
        path = args.destination / f"{volume}.npy"
        output = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.uint8, shape=(len(positions), 388, 388)
        )
        for index, position in enumerate(positions):
            output[index] = simulator._render_at(position)
        output.flush()
        del output
        np.save(
            args.destination / f"{volume}.pos.npy",
            np.array(positions, dtype=np.int8),
            allow_pickle=False,
        )
        print(volume, len(positions), flush=True)


if __name__ == "__main__":
    main()
