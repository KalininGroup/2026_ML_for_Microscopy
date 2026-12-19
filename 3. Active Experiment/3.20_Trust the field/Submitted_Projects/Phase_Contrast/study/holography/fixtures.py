"""Deterministic software examples. No scientific cohort, recorded data or random draws."""
import csv
from pathlib import Path

import numpy as np


CASES = ("default", "bright", "steady", "recovery", "faint", "moving")


def example(case):
    """Make integer-valued toy fringes without shot noise."""
    if case not in CASES:
        raise ValueError("Choose a documented example.")
    r, c = np.indices((128, 128))
    y, x = 2 * np.pi * r / 128, 2 * np.pi * c / 128
    phase = .29 * np.sin(x + .08) + .12 * np.sin(y) * np.cos(x)
    if case == "moving":
        phase = phase + .048 * np.sin(3*y - x)
    phase = phase - phase.mean()
    bg = .12 * np.cos(y) + .07 * np.sin(x)
    data = np.zeros((16, 2, 128, 128), dtype=np.uint16)
    for i in range(16):
        level, visibility = 30., .35
        extra, piston = 0., 0.
        if case == "bright":
            level = 50.
        elif case == "faint":
            level, visibility = 15., .04
        elif case in ("steady", "recovery"):
            level, visibility = (90., .45) if case == "recovery" and i >= 8 else (30., .19)
            piston = .22 * i
        elif case == "moving":
            level, visibility, piston = 94., .34, .16 * i
            # Two deterministic changes. The target remains the phase at pair one.
            old = np.exp(-.5 * (((r - 48) / 9)**2 + ((c - 87) / 12)**2))
            wave = np.exp(-.5 * (((r - 88) / 12)**2 + ((c - 25 - i) / 9)**2))
            extra = .31 * (i > 0) * old - .24 * min(i/8, 1.) * wave
        for j, p in enumerate((phase + extra, 0.)):
            carrier = 28*x + bg + p + piston * (1. if j == 0 else -.6)
            data[i, j] = np.rint(level * (1 + visibility * np.cos(carrier)))
    return data, phase


def ambiguity():
    """A specimen ramp and exactly opposing background give identical total phase."""
    _, phase = example("default")
    ramp = .04 * (np.arange(128) - 63.5) / 64
    left = phase - ramp
    right = phase + ramp
    if not np.allclose(left+ramp, right-ramp, atol=1e-15, rtol=0):
        raise ArithmeticError("The constructed object phases differ.")
    return phase, left, right, np.broadcast_to(ramp, phase.shape)


def save_examples(directory):
    """Create a complete, local simulation input tree. Never overwrite existing files."""
    d = Path(directory)
    d.mkdir(exist_ok=False)
    for name in ("counts", "truth"):
        (d / name).mkdir()
    for name in CASES:
        raw, phase = example(name)
        for folder, data in (("counts", raw), ("truth", phase)):
            with (d / folder / (name + ".npy")).open("xb") as f:
                np.save(f, data, allow_pickle=False)
    with (d / "index.csv").open("x", newline="") as f:
        csv.writer(f).writerows([["scene_id"], *[[name] for name in CASES]])
    raw, _ = example("moving")
    for key, k in (("object", 0), ("reference", 1)):
        with (d / (key + ".npy")).open("xb") as f:
            np.save(f, np.ascontiguousarray(raw[:, k]), allow_pickle=False)
    return dict(examples=list(CASES), synthetic=True, shot_noise=False, recorded_data=False)
