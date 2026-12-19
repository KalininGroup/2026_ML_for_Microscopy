"""Measure the facts behind eucentric_height on the twin (no LLM). Run with the twin up, page closed:

    python factory_zava/factory/probes/eucentric_probe.py --seed 2

It uses the twin's ground truth (allowed for the factory, never for a skill) and answers:
  A. How noisy is one tilt-pair measurement?  (pure image noise; stage-move jitter; full repeat)
  B. Which way does the image shift move when Z goes up, and is the size 2*sin(t)*error?
  C. At the true eucentric height: how big is the leftover shift (the noise floor) at ±1, ±5, ±15 deg?
Takes about 2-4 minutes. Puts Z and tilt back to 0 at the end.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from skimage.filters import window
from skimage.registration import phase_cross_correlation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the factory folder (paths.py)
from paths import MLM3 as ROOT, OUT  # noqa: E402,F401  (ROOT = MLM3_Challenges, next to the team repo)
from mlm3 import skills  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

SIZE, EXPO = 512, 0.1
WIN = window("hann", (SIZE, SIZE))


def err_um(m):
    """Ground truth: stage Z minus eucentric Z, in µm."""
    return float(skills.metrics(m)["eucentricZ_um"])


def pos(m):
    p = m.specimen.stage.position
    return [float(v or 0.0) for v in (p.x, p.y, p.z, p.a, p.b)]


def move(m, x, y, z, a, b=0.0):
    m.specimen.stage.absolute_move(StagePosition(x=float(x), y=float(y), z=float(z), a=float(a), b=float(b)))


def image(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, SIZE, EXPO)
    d = np.asarray(im.data, dtype=float)
    d = (d - d.mean()) / (d.std() or 1.0)
    return d * WIN, float(im.metadata.binary_result.pixel_size.x)


def shift_um(A, B, px):
    """Image shift of A relative to B, as (x = columns, y = rows) in µm."""
    sh, _, _ = phase_cross_correlation(A, B, upsample_factor=20)
    return np.array([sh[1], sh[0]]) * px * 1e6


def tilt_pair(m, x0, y0, z, tdeg):
    t = math.radians(tdeg)
    move(m, x0, y0, z, +t)
    A, px = image(m)
    move(m, x0, y0, z, -t)
    B, _ = image(m)
    s = shift_um(A, B, px)
    move(m, x0, y0, z, 0.0)
    return s


def fmt(v):
    return f"({v[0]:+.3f}, {v[1]:+.3f}) µm  |s|={np.linalg.norm(v):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args()
    t_start = time.time()
    m = skills.connect(a.port)
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    skills.prepare(m, "eucentric_height", a.seed)
    mags = list(m.optics.magnification.available_values)
    low = min(mags, key=lambda v: v.nominal)
    m.optics.magnification.value = low
    x0, y0, z0, _, _ = pos(m)
    e0 = err_um(m)
    _, px = image(m)
    print(f"seed {a.seed}: start Z={z0*1e6:+.3f} µm, TRUE error={e0:+.3f} µm, mag {low.nominal:.0f}x, "
          f"pixel {px*1e9:.2f} nm, field {px*SIZE*1e6:.2f} µm")
    summary = {"seed": a.seed, "start_error_um": e0}

    try:
        # ---------- A. noise
        print("\nA1. Two images, no move at all (pure image noise):")
        move(m, x0, y0, z0, 0.0)
        I1, px = image(m)
        I2, _ = image(m)
        s = shift_um(I1, I2, px)
        print("   shift", fmt(s))
        summary["A1_no_move_um"] = float(np.linalg.norm(s))

        print("A2. Same tilt +1° twice, with a trip to -1° and back in between (stage-move jitter):")
        t = math.radians(1.0)
        move(m, x0, y0, z0, t); J1, _ = image(m)
        move(m, x0, y0, z0, -t); move(m, x0, y0, z0, t); J2, _ = image(m)
        s = shift_um(J1, J2, px)
        print("   shift", fmt(s))
        summary["A2_return_jitter_um"] = float(np.linalg.norm(s))

        print("A3. The full ±1° tilt-pair measurement repeated 3x at the same Z:")
        reps = [tilt_pair(m, x0, y0, z0, 1.0) for _ in range(3)]
        for r in reps:
            print("   ", fmt(r))
        spread = float(np.max(np.std(reps, axis=0)))
        print(f"   spread (std, worst axis) {spread:.3f} µm  -> as a height error at ±1°: "
              f"{spread / (2 * math.sin(t)):.1f} µm")
        summary["A3_pair_std_um"] = spread

        # ---------- B. slope and sign
        print("\nB. ±1° tilt pairs at Z-20, Z, Z+20 µm (TRUE error printed with each):")
        rows = []
        for dz in (-20e-6, 0.0, 20e-6):
            move(m, x0, y0, z0 + dz, 0.0)
            e = err_um(m)
            s = tilt_pair(m, x0, y0, z0 + dz, 1.0)
            rows.append((e, s))
            pred = 2 * math.sin(t) * e
            print(f"   Z{dz*1e6:+5.0f}: true error {e:+8.3f} µm  shift {fmt(s)}  (theory |s| = {abs(pred):.3f})")
        E = np.array([r[0] for r in rows])
        S = np.array([r[1] for r in rows])
        k = np.array([np.polyfit(E, S[:, i], 1)[0] for i in (0, 1)])   # µm of shift per µm of error
        print(f"   fitted k (shift per µm error) = ({k[0]:+.4f}, {k[1]:+.4f}), |k|={np.linalg.norm(k):.4f}, "
              f"theory 2*sin(1°)={2*math.sin(t):.4f}")
        print(f"   -> when Z goes UP, the shift moves along ({np.sign(k[0]):+.0f} x, {np.sign(k[1]):+.0f} y), "
              f"mostly along the {'x (columns)' if abs(k[0]) > abs(k[1]) else 'y (rows)'} axis")
        summary["B_k_per_um"] = k.tolist()

        # ---------- C. noise floor at the true eucentric height
        z_eu = z0 - e0 * 1e-6          # error = Z - eucentric Z, so the target is Z - error
        move(m, x0, y0, z_eu, 0.0)
        print(f"\nC. At the TRUE eucentric height (error now {err_um(m):+.3f} µm): leftover shift, 2x per tilt:")
        summary["C"] = {}
        for tdeg in (1.0, 5.0, 15.0):
            ss = [tilt_pair(m, x0, y0, z_eu, tdeg) for _ in range(2)]
            g = 2 * math.sin(math.radians(tdeg))
            worst = max(np.linalg.norm(v) for v in ss)
            for v in ss:
                print(f"   ±{tdeg:4.1f}°: {fmt(v)}  -> looks like a height error of {np.linalg.norm(v)/g:.2f} µm")
            summary["C"][f"{tdeg:g}deg_height_noise_um"] = float(worst / g)
    finally:
        try:
            move(m, x0, y0, 0.0, 0.0)
        except Exception as ex:
            print("could not reset the stage:", ex)
    print(f"\nSUMMARY {json.dumps(summary)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
