"""Run the same pair intersection across all submitted methods in a panel."""

import argparse
from pathlib import Path

from exchange import inputs
from score import evaluate


def compare(run, split, ids, output, controls=True):
    folder = run / ("unet" if split in ("organizer", "warp") else "simulation") / split
    meta = inputs(folder)
    if split == "organizer":
        meta = meta[200:]
    methods = {}
    if controls:
        methods["Atomap"] = run / "atomap" / f"{split}.csv"
        methods["Atomap_fit"] = run / "unet" / split / "atomap" / "adaptive.csv"
    for model in ids:
        path = run / "unet" / split / model
        for stage in ("peak", "centroid", "periodic", "local", "adaptive"):
            methods[f"{model}_{stage}"] = path / f"{stage}.csv"
    for path in methods.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    evaluate(folder, meta, methods, output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("split")
    ap.add_argument("output", type=Path)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--no-controls", dest="controls", action="store_false")
    compare(**vars(ap.parse_args()))
