"""Second eucentric probe (no LLM): where does the random image shift come from, and what beats it?

    python factory_zava/factory/probes/eucentric_probe2.py --seed 2

  D. 5 images without any move, timed, at 3 magnifications: drift (grows with time) or random jitter?
     Is the jitter fixed in µm (stage/specimen) or in pixels (then a higher magnification helps)?
  E. At the true eucentric height + 3 µm: tilt pairs at ±15, ±30, ±45 deg, 3x each:
     the clean shift direction (well above the noise) and the height noise per tilt.
Uses the twin's ground truth (allowed for the factory). About 3 minutes. Puts Z, tilt, mag back at the end.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eucentric_probe import ROOT, err_um, image, move, pos, shift_um, skills, tilt_pair  # noqa: E402,F401
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402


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
    mags = sorted(m.optics.magnification.available_values, key=lambda v: v.nominal)
    x0, y0, z0, _, _ = pos(m)
    e0 = err_um(m)
    z_eu = z0 - e0 * 1e-6
    print(f"seed {a.seed}: TRUE start error {e0:+.3f} µm")
    summary = {"seed": a.seed, "D": {}, "E": {}}
    try:
        # ---------- D. jitter vs drift, and µm vs pixels
        move(m, x0, y0, z_eu, 0.0)
        picks = [mags[0]] + [min(mags, key=lambda v: abs(math.log(v.nominal / t))) for t in (20_000, 60_000)]
        for mg in picks:
            m.optics.magnification.value = mg
            ims, ts = [], []
            for _ in range(5):
                ims.append(image(m))
                ts.append(time.time())
            px = ims[0][1]
            rel = [shift_um(ims[i][0], ims[0][0], px) for i in range(1, 5)]
            print(f"\nD. {mg.nominal:.0f}x (pixel {px*1e9:.2f} nm, field {px*512*1e6:.2f} µm): "
                  f"shift of images 2..5 vs image 1, no move:")
            for i, s in enumerate(rel, start=2):
                print(f"   image {i} (+{ts[i-1]-ts[0]:4.1f} s): ({s[0]:+.3f}, {s[1]:+.3f}) µm "
                      f"= ({s[0]/px*1e-6:+.1f}, {s[1]/px*1e-6:+.1f}) px")
            r = float(np.std(np.array(rel), axis=0).max())
            print(f"   spread {r:.3f} µm = {r/px*1e-6:.1f} px")
            summary["D"][f"{mg.nominal:.0f}x"] = {"spread_um": r, "spread_px": r / px * 1e-6}
        m.optics.magnification.value = mags[0]

        # ---------- E. large tilts, 3 µm above eucentric
        zt = z_eu + 3e-6
        move(m, x0, y0, zt, 0.0)
        print(f"\nE. Z = eucentric + 3 µm (TRUE error {err_um(m):+.3f} µm), lowest mag, 3 pairs per tilt:")
        for tdeg in (15.0, 30.0, 45.0):
            try:
                ss = np.array([tilt_pair(m, x0, y0, zt, tdeg) for _ in range(3)])
            except Exception as ex:
                print(f"   ±{tdeg:.0f}°: FAILED ({ex})")
                continue
            g = 2 * math.sin(math.radians(tdeg))
            mean = ss.mean(axis=0)
            for v in ss:
                print(f"   ±{tdeg:4.1f}°: ({v[0]:+.3f}, {v[1]:+.3f}) µm  -> height {np.linalg.norm(v)/g:.2f} µm")
            noise_h = float(np.linalg.norm(ss.std(axis=0)) / g)
            d = mean / (np.linalg.norm(mean) or 1)
            print(f"   ±{tdeg:4.1f}°: mean ({mean[0]:+.3f}, {mean[1]:+.3f}), expected |s| {g*3:.3f} µm, "
                  f"direction ({d[0]:+.2f}, {d[1]:+.2f}), height noise per pair {noise_h:.2f} µm")
            summary["E"][f"{tdeg:g}deg"] = {"mean_um": mean.tolist(), "expected_um": g * 3,
                                           "height_noise_um": noise_h}
    finally:
        try:
            move(m, x0, y0, 0.0, 0.0)
            m.optics.magnification.value = mags[0]
        except Exception as ex:
            print("could not reset:", ex)
    print(f"\nSUMMARY {json.dumps(summary)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
