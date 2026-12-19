"""Condense aggregate reports only. Excludes coordinates, per-image data and weights."""

import csv
from pathlib import Path
import sys


def compact(value):
    try:
        return format(float(value), ".8g")
    except ValueError:
        return value


def collect(results, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "curves", "contrasts"):
        with (dest / f"{name}.csv").open("w", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            header = None
            for split in (
                "historical",
                "organizer",
                "warp",
                "dev",
                "test",
                "seeds",
                "review",
                "multislice",
            ):
                p = results / split / f"{name}.csv"
                if not p.exists():
                    continue
                with p.open() as f:
                    data = csv.DictReader(f)
                    if header is None:
                        header = data.fieldnames
                        writer.writerow(["split", *header])
                    assert data.fieldnames == header
                    for row in data:
                        if name == "curves" and row["set"] != "common":
                            continue
                        if name == "contrasts" and row["method"] != "v0_37_adaptive":
                            continue
                        writer.writerow([split, *map(compact, row.values())])


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
