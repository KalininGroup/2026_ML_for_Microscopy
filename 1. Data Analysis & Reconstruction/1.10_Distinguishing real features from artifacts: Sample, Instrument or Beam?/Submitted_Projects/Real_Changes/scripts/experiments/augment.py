"""Make more tuning recordings from simulated ones by adding realistic noise after simulation.

    uv run python -m scripts.experiments.augment SOURCE_SERIES_FOLDER 60     the 60 of seeds 1-2, 10 copies: data/augmented-60/
    uv run python -m scripts.experiments.augment SOURCE_SERIES_FOLDER 600    the 600 of seeds 1-20, 5 copies: data/augmented-600/
    uv run python -m scripts.experiments.augment SOURCE_SERIES_FOLDER seeds3-4   seeds 3 and 4, 3 copies: data/augmented-seeds3-4/

Each tuning recording is copied COPIES times. Copy 0 is unchanged; every other
copy gets harmless noises at random, sometimes one instrument noise, and rarely one imitated noise outside the three
causes (see pick), so a copy can carry several at once. flags.csv keeps a
0/1 column per noise type (and where it applies, the frame it starts at), so every later analysis can be scored.

The TEM-view frames are already counts with Poisson noise, so blurs and warps here act on noisy counts: an
approximation. "charging" and "contamination" are imitations, because TEM-view does not simulate them.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, shift

HERE = Path(__file__).resolve().parents[2]
SOURCE_CASES = HERE / "data" / "synthetic" / "cases.csv"
PRESETS = {"60": ((1, 2), 10), "600": (range(1, 21), 5), "seeds3-4": ((3, 4), 3)}   # seeds, copies of each
P_HARMLESS, P_FAULT, P_OUTSIDE = 0.3, 0.3, 0.1
# what each noise does to the cause the challenge asks for: instrument, unchanged, or outside the three causes
EFFECT = {"hot_pixels": "instrument", "dead_pixels": "instrument", "bad_line": "instrument", "vibration": "instrument",
          "focus_drift": "instrument", "contamination": "outside", "charging": "outside"}
# noise type: what it does to the recording, and whether the challenge would call it a fault of the instrument
NOISES = {
    "hot_pixels": "4-14 pixels 2-6x too bright from one frame on (stays in the detector frame): instrument",
    "dead_pixels": "4-14 pixels read zero from one frame on: instrument",
    "bad_line": "one row or column with gain off by 10-60 % from one frame on: instrument",
    "gain_pattern": "a fixed smooth brightness pattern of 2-8 % in every frame (bad flat-field): harmless",
    "cosmic": "1-3 bright spots or short streaks in a single frame: harmless",
    "readout": "extra Gaussian noise of 0.3-1.5x the counting noise in every frame: harmless",
    "flicker": "each frame's brightness scaled by 1 +- 2-8 % (beam current): harmless",
    "saturation": "counts clipped at the 97-99.5th percentile: harmless",
    "vibration": "a 1-3 pixel motion blur in one direction from one frame on: instrument",
    "focus_drift": "a blur that grows steadily over the frames (slow focus drift): instrument",
    "contamination": "imitated: darkening of 2-8 % and growing blur over the frames: none of the three causes",
    "charging": "imitated: a local bulge that bends the image by up to 1-2 pixels, growing: none of the three causes",
}


def smooth_field(rng, shape, depth):
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]] / shape[0] - 0.5
    terms = [x, y, x * y, x**2, y**2]
    return 1 + depth * sum(rng.normal() * t for t in terms) / 1.5


def motion_blur(frame, length, angle):
    steps = np.linspace(-length / 2, length / 2, 7)
    return np.mean([shift(frame, (s * np.sin(angle), s * np.cos(angle)), order=1, mode="wrap") for s in steps], 0)


def add(frames, kind, rng, onset):
    f = frames.astype(float)
    n, h, w = f.shape
    mean = f.mean()
    if kind == "hot_pixels":
        spots = rng.integers(0, h, (int(rng.integers(4, 15)), 2))
        f[onset:, spots[:, 0], spots[:, 1]] *= rng.uniform(2, 6)
    elif kind == "dead_pixels":
        spots = rng.integers(0, h, (int(rng.integers(4, 15)), 2))
        f[onset:, spots[:, 0], spots[:, 1]] = 0
    elif kind == "bad_line":
        at = int(rng.integers(5, h - 5))
        gain = 1 + rng.choice([-1, 1]) * rng.uniform(0.1, 0.6)
        if rng.random() < 0.5:
            f[onset:, :, at] *= gain
        else:
            f[onset:, at, :] *= gain
    elif kind == "gain_pattern":
        f *= smooth_field(rng, (h, w), rng.uniform(0.02, 0.08))
    elif kind == "cosmic":
        k = int(rng.integers(0, n))
        for _ in range(int(rng.integers(1, 4))):
            y, x = rng.integers(2, h - 2, 2)
            length = int(rng.integers(1, 6))
            angle = rng.uniform(0, np.pi)
            for t in range(length):
                yy, xx = int(y + t * np.sin(angle)) % h, int(x + t * np.cos(angle)) % w
                f[k, yy, xx] += mean * rng.uniform(5, 20)
    elif kind == "readout":
        f += rng.normal(0, rng.uniform(0.3, 1.5) * np.sqrt(mean), f.shape)
    elif kind == "flicker":
        f *= (1 + rng.uniform(-1, 1, n) * rng.uniform(0.02, 0.08))[:, None, None]
    elif kind == "saturation":
        f = np.minimum(f, np.percentile(f, rng.uniform(97, 99.5)))
    elif kind == "vibration":
        length, angle = rng.uniform(1, 3), rng.uniform(0, np.pi)
        f[onset:] = [motion_blur(a, length, angle) for a in f[onset:]]
    elif kind == "focus_drift":
        top = rng.uniform(0.5, 1.5)
        f = np.array([gaussian_filter(a, top * k / (n - 1)) if k else a for k, a in enumerate(f)])
    elif kind == "contamination":
        dark, top = rng.uniform(0.02, 0.08), rng.uniform(0.3, 1.0)
        f = np.array([gaussian_filter(a, top * k / (n - 1)) * (1 - dark * k / (n - 1)) for k, a in enumerate(f)])
    elif kind == "charging":
        cy, cx = rng.uniform(0.2, 0.8, 2) * h
        size, top = rng.uniform(0.1, 0.3) * h, rng.uniform(1, 2)
        y, x = np.mgrid[0:h, 0:w].astype(float)
        bump = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * size**2))
        dy, dx = (y - cy) / size, (x - cx) / size
        for k in range(1, n):
            amount = top * k / (n - 1) * bump
            f[k] = map_coordinates(f[k], [y - amount * dy, x - amount * dx], order=1, mode="reflect")
    return np.clip(f, 0, None)


def pick(rng):
    """Harmless noises, each with probability P_HARMLESS; with P_FAULT one instrument noise; with P_OUTSIDE one
    imitated noise outside the three causes. So most copies keep their cause, as on a real microscope."""
    present = [k for k in NOISES if k not in EFFECT and rng.random() < P_HARMLESS]
    if rng.random() < P_FAULT:
        present.append(str(rng.choice([k for k, e in EFFECT.items() if e == "instrument"])))
    if rng.random() < P_OUTSIDE:
        present.append(str(rng.choice([k for k, e in EFFECT.items() if e == "outside"])))
    return present


def cause(origin, present):
    """The cause the challenge would name for a copy: an added instrument noise makes it instrument."""
    if any(EFFECT.get(k) == "outside" for k in present):
        return "outside"
    return "instrument" if any(EFFECT.get(k) == "instrument" for k in present) else origin


def main(source: Path, preset: str):
    seeds, copies = PRESETS[preset]
    out = HERE / "data" / f"augmented-{preset}"
    with open(HERE / "data" / "synthetic" / "labels.csv") as fh:
        origins = {r["case"]: r["origin"] for r in csv.DictReader(fh)}
    with open(SOURCE_CASES) as fh:
        cases = [r for r in csv.DictReader(fh) if int(r["case"].split("-")[1]) in seeds]
    (out / "series").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows, flags = [], []
    for case in cases:
        raw = np.load(source / Path(case["file"]).name)
        for copy in range(copies):
            name = f"{case['case']}-a{copy:02d}"
            present = [] if copy == 0 else pick(rng)
            onset = int(rng.integers(1, len(raw["frames"])))
            frames = raw["frames"].astype(float)
            for kind in present:
                frames = add(frames, kind, rng, onset)
            np.savez_compressed(out / "series" / f"{name}.npz", frames=np.round(frames).astype(np.uint16),
                                stage_nm=raw["stage_nm"])
            rows.append(dict(case, case=name, file=f"series/{name}.npz"))
            flags.append(dict(case=name, source=case["case"], onset=onset, origin=cause(origins[case["case"]], present),
                              **{k: int(k in present) for k in NOISES}))
    for path, table in ((out / "cases.csv", rows), (out / "flags.csv", flags)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, table[0].keys())
            w.writeheader()
            w.writerows(table)
    print(len(rows), "recordings;", {k: sum(f[k] for f in flags) for k in NOISES})


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
