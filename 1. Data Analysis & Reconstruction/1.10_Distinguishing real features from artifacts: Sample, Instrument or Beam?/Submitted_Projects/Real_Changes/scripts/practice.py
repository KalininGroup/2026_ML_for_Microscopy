"""Simulate labelled practice series with the organisers' simulator, in the same file layout as the challenge data.

    TEMVIEW_ROOT=/path/to/TEM-view uv run --group simulator python practice.py OUT SEED COUNT

The ranges below are our own choice, not the organisers' recipe, and no challenge case is imitated one by one.
The series are used to check the method, not to train a model.
"""
import csv
import os
import sys
from pathlib import Path

import nodejs_wheel
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "starter-kit" / "kit"))
import temview_kit as tk  # noqa: E402

FOV_NM = dict(gr=6, bio=40, au=20, si=20, sto=20, mof=20)
DEFOCUS_NM = dict(gr=(-12, -3), bio=(-2000, -800), au=(-90, -20), si=(-90, -20), sto=(-90, -20), mof=(-400, -100))
FOCUS_STEP_NM = dict(gr=(3, 8), bio=(300, 900), au=(15, 60), si=(15, 60), sto=(15, 60))
ASTIGMATISM_NM = dict(gr=(2, 6), bio=(150, 500), au=(10, 40), si=(10, 40), sto=(10, 40))
COUNTS = dict(gr=(11000, 30000), bio=(3000, 10000), au=(400, 2800), si=(400, 2800), sto=(800, 2800), mof=(400, 3000))
QUIET_DOSE = dict(gr=(100, 1000), bio=(0.2, 0.9), au=(3, 100), si=(3, 100), sto=(3, 100))      # e/A2/s
DAMAGING_DOSE = dict(gr=(2500, 7500), bio=(1.5, 4.5), mof=(0.3, 2.5))
FRAMES, SIZE, STEPS_PER_FRAME = 5, 112, 40      # 40 steps of 50 ms: 2 s between frames


def simulate(tem, rng):
    origin = str(rng.choice(["sample", "instrument", "beam"]))
    specimen = str(rng.choice(["gr", "bio", "mof"] if origin == "beam" else ["gr", "bio", "au", "si", "sto"]))
    kV = {"gr": 200 if origin == "beam" else 80, "bio": 300, "mof": 300}.get(specimen, 200)
    rate = float(np.exp(rng.uniform(*np.log((DAMAGING_DOSE if origin == "beam" else QUIET_DOSE)[specimen]))))
    defocus = rng.uniform(*DEFOCUS_NM[specimen])
    onset, kind = int(rng.integers(1, FRAMES)), "none"
    if origin == "instrument":
        kind = str(rng.choice(["focus", "astigmatism", "drift", "defect"]))
    tem.set(mode="tem", specimen=specimen, kV=kV, fov_nm=FOV_NM[specimen], defocus_nm=defocus, dose=2 * rate)
    tem.aberrations(A1=[0, 0])
    tem.fresh_specimen()
    pixel_nm = FOV_NM[specimen] / 224
    start = rng.uniform(-1, 1, 2) * 20 * pixel_nm
    tem._t.call("move", dict(dx_nm=start[0], dy_nm=start[1]))
    sign = rng.choice([-1, 1])
    angle = rng.uniform(0, 2 * np.pi)
    velocity = rng.uniform(1.5, 4) * pixel_nm * np.array([np.cos(angle), np.sin(angle)])
    logged, frames = np.zeros((FRAMES, 2)), []
    for k in range(FRAMES):
        if k:
            step = rng.uniform(-8, 8, 2) * pixel_nm
            logged[k] = logged[k - 1] + step
            if kind == "drift" and k >= onset:
                step = step + velocity
            if kind == "focus" and k == onset:
                tem.set(defocus_nm=defocus + sign * rng.uniform(*FOCUS_STEP_NM[specimen]))
            if kind == "astigmatism" and k == onset:
                tem.aberrations(A1=[float(rng.uniform(*ASTIGMATISM_NM[specimen])), float(rng.uniform(0, 180))])
            tem._t.call("move", dict(dx_nm=step[0], dy_nm=step[1]))
            tem.step(STEPS_PER_FRAME - 2)
        image = tem.acquire(2).image[:SIZE, :SIZE]
        frames.append(image / image.mean())
    counts = rng.uniform(*COUNTS[specimen])
    frames = np.array(frames) * counts
    if kind == "defect":
        hot = rng.integers(0, SIZE, (int(rng.integers(4, 15)), 2))
        frames[onset:, hot[:, 0], hot[:, 1]] *= rng.uniform(2, 6)
        frames[onset:, :, int(rng.integers(5, SIZE - 5))] *= 1 + rng.choice([-1, 1]) * rng.uniform(0.1, 0.6)
    frames = rng.poisson(np.clip(frames, 0, None)).astype(np.uint16)
    stage = logged + rng.normal(0, 0.02, logged.shape)
    stage -= stage[0]
    row = dict(specimen=specimen, kV=kV, pixel_A=round(pixel_nm * 10, 4), frame_interval_s=2.0,
               dose_e_per_A2_per_s=round(rate, 3), counts_per_px=round(counts))
    truth = dict(origin=origin, kind=kind, onset=onset if origin == "instrument" else "")
    return frames, stage.astype(np.float32), row, truth


if __name__ == "__main__":
    out, seed, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    node = Path(nodejs_wheel.__file__).parent / "bin"
    os.environ["PATH"] = f"{node}{os.pathsep}{os.environ['PATH']}"
    (out / "series").mkdir(parents=True, exist_ok=True)
    tem, rng, rows, truths = tk.connect(), np.random.default_rng(seed), [], []
    for i in range(count):
        frames, stage, row, truth = simulate(tem, rng)
        name = f"practice-{seed:02d}-{i:03d}"
        np.savez_compressed(out / "series" / f"{name}.npz", frames=frames, stage_nm=stage)
        rows.append(dict(case=name, split="dev", file=f"series/{name}.npz", **row))
        truths.append(dict(case=name, **truth))
    for path, table in ((f"cases-{seed:02d}.csv", rows), (f"labels-{seed:02d}.csv", truths)):
        with open(out / path, "w", newline="") as f:
            w = csv.DictWriter(f, table[0].keys())
            w.writeheader()
            w.writerows(table)
