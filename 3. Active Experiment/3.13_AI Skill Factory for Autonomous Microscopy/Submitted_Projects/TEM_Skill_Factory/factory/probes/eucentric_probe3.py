"""Third eucentric probe (no LLM): why are tilt-pair measurements junk when the sample is too LOW?

    python factory_zava/factory/probes/eucentric_probe3.py --seed 103

Seen in the factory logs: at 20000x the 3 repeated ±0.5° tilt pairs agree within a few nm when the height error
is positive (seeds 1, 101, 102), and scatter by hundreds of nm when it is negative (seeds 2, 103). Every seed
starts with defocus = 30 µm. Hypothesis: lens defocus and height error add up to a very blurred image.

  F. At the start height: change the objective defocus in steps; do the repeats agree?
  G. At the start defocus: move Z up in steps; do the repeats agree?
Each row prints: the twin's true height error and defocus (ground truth, allowed for the factory), the image
contrast (std/mean, a sharpness sign a skill COULD use) and the spread of 3 tilt pairs (small = good).
About 3-4 minutes. Puts Z, tilt, defocus and magnification back at the end.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eucentric_probe import err_um, move, pos, skills, tilt_pair  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import StagePosition  # noqa: E402

TILT = 0.5  # deg, as in the rough step of the recipe


def contrast(m):
    d = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data, dtype=float)
    return float(d.std() / (abs(d.mean()) or 1.0))


def row(m, label, x0, y0, z):
    t = skills.metrics(m)
    c = contrast(m)
    ss = np.array([tilt_pair(m, x0, y0, z, TILT) for _ in range(3)]) * 1e3  # nm
    spread = float(np.linalg.norm(ss.std(axis=0)))
    shifts = "; ".join(f"({v[0]:+.0f},{v[1]:+.0f})" for v in ss)
    verdict = "GOOD" if spread < 30 else "bad"
    print(f"   {label:<26} true error {t['eucentricZ_um']:+7.2f} µm  true defocus {t['defocus_nm']/1e3:+7.2f} µm  "
          f"contrast {c:.4f}  shifts nm {shifts}  spread {spread:6.1f} nm  {verdict}")
    return {"label": label, "err_um": t["eucentricZ_um"], "defocus_um": t["defocus_nm"] / 1e3,
            "contrast": c, "spread_nm": spread}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=103)
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args()
    t_start = time.time()
    m = skills.connect(a.port)
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    skills.prepare(m, "eucentric_height", a.seed)
    mags = list(m.optics.magnification.available_values)
    old_mag = m.optics.magnification.value
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 20_000)))
    foc = m.optics.focusing.tem
    df0 = float(foc.defocus)
    x0, y0, z0, _, _ = pos(m)
    print(f"seed {a.seed}: TRUE start error {err_um(m):+.3f} µm, objective defocus setting {df0*1e6:+.2f} µm, "
          f"mag {m.optics.magnification.value.nominal:.0f}x, tilt pairs ±{TILT}°")
    out = {"seed": a.seed, "F": [], "G": []}
    try:
        print("\nF. Start height, objective defocus changed (setting = start + offset):")
        for off in (0, -15, -30, -45, -60, +15, +30):
            foc.defocus = df0 + off * 1e-6
            out["F"].append(row(m, f"defocus offset {off:+d} µm", x0, y0, z0))
        foc.defocus = df0

        print("\nG. Start defocus, stage Z moved up:")
        for dz in (0, 10, 20, 30, 40):
            z = z0 + dz * 1e-6
            move(m, x0, y0, z, 0.0)
            out["G"].append(row(m, f"Z {dz:+d} µm", x0, y0, z))
    finally:
        try:
            foc.defocus = df0
            move(m, x0, y0, 0.0, 0.0)
            m.optics.magnification.value = old_mag
        except Exception as ex:
            print("could not reset:", ex)
    print(f"\nSUMMARY {json.dumps(out)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
