"""Show the twin's illumination state (and optionally reset it), to find out what a previous program left behind.

    python factory_zava/factory/probes/twin_status.py            # only look
    python factory_zava/factory/probes/twin_status.py --reset    # intensity 0, beam shift 0, gun shift 0, tilt 0, Z 0

The bench's prepare() does not reset intensity, beam shift, gun shift or the C2 aperture, so whatever a probe or a
skill left there stays for the next run. "Normal" = what probe 1 read at its start (after the working eucentric
runs): intensity 0.000 (wide beam filling the view), beam shift (0, 0), gun shift (0, 0).
Also takes one 512 px image at 20000x and reports how even it is (a sample image: std/mean ~0.1-0.2; a beam spot or
disc on a dark background: std/mean > 1).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the factory folder (paths.py)
from paths import MLM3 as ROOT, OUT  # noqa: E402,F401  (ROOT = MLM3_Challenges, next to the team repo)
from mlm3 import skills  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, StagePosition  # noqa: E402


def show(m, label):
    o, d = m.optics, m.optics.deflectors
    p = m.specimen.stage.position
    c2 = o.aperture_mechanisms.C2.position
    try:
        gs = d.gun_shift
        gs_t = f"({gs.x:+.3f}, {gs.y:+.3f})"
    except Exception as ex:
        gs_t = f"n/a ({ex})"
    print(f"{label}:")
    print(f"   intensity {float(o.intensity):.3f}   beam shift ({d.beam_shift.x*1e6:+.3f}, {d.beam_shift.y*1e6:+.3f}) µm"
          f"   gun shift {gs_t}")
    print(f"   C2 aperture ({c2.x*1e6:+.2f}, {c2.y*1e6:+.2f}) µm   magnification {o.magnification.value.nominal:.0f}x"
          f"   defocus {float(o.focusing.tem.defocus)*1e6:+.2f} µm")
    print(f"   stage x {float(p.x or 0)*1e6:+.2f} y {float(p.y or 0)*1e6:+.2f} z {float(p.z or 0)*1e6:+.2f} µm, "
          f"a {np.degrees(float(p.a or 0)):+.2f}°")
    mags = list(o.magnification.available_values)
    old = o.magnification.value
    o.magnification.value = min(mags, key=lambda v: abs(np.log(v.nominal / 20000)))
    a = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data, dtype=float)
    o.magnification.value = old
    r = a.std() / max(abs(a.mean()), 1e-9)
    print(f"   image at 20000x: mean {a.mean():.0f}, std/mean {r:.2f}  -> "
          + ("looks like the SAMPLE (even illumination)" if r < 0.6 else "looks like a BEAM SPOT/DISC, not the sample"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args()
    m = skills.connect(a.port)
    show(m, "NOW")
    if a.reset:
        o, d = m.optics, m.optics.deflectors
        o.intensity = 0.0
        d.beam_shift = Point(0.0, 0.0)
        try:
            d.gun_shift = Point(0.0, 0.0)
        except Exception as ex:
            print("   gun shift not reset:", ex)
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
        show(m, "AFTER RESET")


if __name__ == "__main__":
    main()
