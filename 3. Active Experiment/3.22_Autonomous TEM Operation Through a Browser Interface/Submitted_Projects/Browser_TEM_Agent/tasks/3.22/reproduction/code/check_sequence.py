"""Read the displayed values at six ordered checkpoints without starting a browser."""
import argparse
from pathlib import Path
from PIL import Image
from reader import confirmed, panel_row, physical_focus, report


def check(folder, start):
    wrong = start + (5 if start >= -60 else -5)
    stages = [
        ("challenge-start", start),
        ("wrong-turn", wrong),
        ("joint-confirmation", -60),
        ("stale-challenge", -30),
        ("restored", -60),
        ("final-confirmation", -60),
    ]
    previous = -1
    for stage, expected in stages:
        path, = folder.glob(f"*-{stage}.png")
        order = int(path.name.split("-")[0])
        if order <= previous:
            raise ValueError(f"{path.name} out of order")
        previous = order
        with Image.open(path) as image:
            if image.size != (1280, 800):
                raise ValueError(f"{path.name} wrong viewport")
            y = panel_row(image, "FOCUS")
            value = physical_focus(image, y) if y is not None else None
            if value != expected:
                raise ValueError(f"{path.name} expected {expected} nm, read {value}")
            if stage in ("challenge-start", "wrong-turn"):
                continue
            goals = report(image)
            if goals["goals"] != 2 or confirmed(goals, value) != (expected == -60):
                raise ValueError(f"{path.name} could not certify the displayed goals")
    print(folder.name, "passed", [value for _, value in stages], "nm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    for pair, start in enumerate((-20, 35, 45, -100, 60), 1):
        for arm in ("candidate", "revised"):
            check(args.runs / f"p{pair}-{arm}", start)
