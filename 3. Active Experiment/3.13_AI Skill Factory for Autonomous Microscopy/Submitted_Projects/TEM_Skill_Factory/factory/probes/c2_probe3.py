"""C2-aperture probe 3 (no LLM): (1) does prepare() put the aperture off centre by itself? (2) can the gun shift remove
the beam walk that remains when the aperture is at its TRUE centre?

    python factory_zava/factory/probes/c2_probe3.py --seed 1

Background (twin source, engine/core.py intensity_walk / c2_off_axis): when the intensity changes, the beam walks by
  (aperture error) * w   +   (beam off the C2 lens axis: hidden H.cax - calign + gun-shift error * gsC2)
A skill sees only the sum. Probe 2 found a 12.9 px walk at the true aperture centre (7300x, intensity 0.40/0.45/0.55):
centring the walk with the aperture alone would leave it ~5 µm off (bench needs < 0.2 µm).
  P. prepare() seed 1, seed 2, seed 1 again: aperture position and misalignment each time.
  G. Aperture at its true centre, spot centred with beam shift; walk (spread vs spot centre), then gun-shift steps:
     does the walk change, and the twin's hidden "C2 lens off axis" number?
Uses the twin's ground truth (allowed for the factory). About 3-4 minutes. Restores everything it changed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2_probe2 import at, centre_spot, disc, skills  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, StagePosition  # noqa: E402

SPOT_I, SPREAD_I = 0.45, (0.40, 0.55)       # from probe 2, at 7300x


def hidden(m):
    t = skills.metrics(m)
    return {k: t.get(k) for k in ("c2Aperture", "c2LensOffAxis_um", "intensityWalk_nm", "beamShift", "gunShift")}


def walk(m, label):
    c0 = at(m, SPOT_I)["c"]
    cs = [at(m, i)["c"] for i in SPREAD_I]
    if c0 is None or any(c is None for c in cs):
        print(f"   [{label}] a disc is out of view")
        return None
    d = [c - c0 for c in cs]
    h = hidden(m)
    print(f"   [{label}] walk spot->spread: " + "; ".join(f"i={i:.2f} ({v[0]:+.2f},{v[1]:+.2f}) px" for i, v in zip(SPREAD_I, d))
          + f"  |max| {max(np.hypot(*v) for v in d):.2f} px   TRUE: " + ", ".join(f"{k} {v}" for k, v in h.items()))
    return float(max(np.hypot(*v) for v in d))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--seed", type=int, default=1)
    ap_.add_argument("--port", type=int, default=7524)
    a = ap_.parse_args()
    t_start = time.time()
    m = skills.connect(a.port)
    c2, defl, mag = m.optics.aperture_mechanisms.C2, m.optics.deflectors, m.optics.magnification
    out = {"seed": a.seed}

    # ---------- P. does prepare() move the aperture?
    print("P. prepare() and the aperture position:")
    for s in (a.seed, a.seed + 1, a.seed):
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
        skills.prepare(m, "center_c2_aperture", s)
        q = c2.position
        print(f"   seed {s}: aperture at ({q.x*1e6:+.2f}, {q.y*1e6:+.2f}) µm, misalignment {hidden(m)['c2Aperture']}")
    q0 = c2.position
    c2.position = Point(q0.x + 5e-6, q0.y)
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    skills.prepare(m, "center_c2_aperture", a.seed)
    q = c2.position
    print(f"   aperture moved +5 µm in x, then seed {a.seed} again: aperture at ({q.x*1e6:+.2f}, {q.y*1e6:+.2f}) µm, "
          f"misalignment {hidden(m)['c2Aperture']}  (unchanged position = prepare() does not set the aperture)")
    c2.position = q0

    # ---------- G. gun shift vs. walk at the true aperture centre
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    skills.prepare(m, "center_c2_aperture", a.seed)
    i0, ap0, bs0, mag0 = float(m.optics.intensity), c2.position, defl.beam_shift, mag.value
    try:
        gs0 = defl.gun_shift
        print(f"\ngun shift readable: ({gs0.x}, {gs0.y})")
    except Exception as ex:
        print(f"\ngun shift NOT readable: {ex}")
        gs0 = None
    p = m.specimen.stage.position
    x0, y0, z0 = float(p.x or 0), float(p.y or 0), float(p.z or 0)
    try:
        eu = float(skills.metrics(m)["eucentricZ_um"])
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=z0 - eu * 1e-6, a=0.0, b=0.0))
        mags = sorted(mag.available_values, key=lambda v: v.nominal)
        mag.value = min(mags, key=lambda v: abs(np.log(v.nominal / 7300)))
        # aperture to its true centre, from two +2 µm test steps and the bench's misalignment number (20 µm/unit)
        m0, st, u = hidden(m)["c2Aperture"], 2.0, 20.0
        es = []
        for dx, dy in ((st, 0.0), (0.0, st)):
            c2.position = Point(ap0.x + dx * 1e-6, ap0.y + dy * 1e-6)
            es.append(((hidden(m)["c2Aperture"] ** 2 - m0 ** 2) * u * u - st * st) / (2 * st))
        c2.position = Point(ap0.x - es[0] * 1e-6, ap0.y - es[1] * 1e-6)
        print(f"\nG. eucentric height, 7300x; aperture moved by ({-es[0]:+.2f}, {-es[1]:+.2f}) µm to its true centre:")
        centre_spot(m, SPOT_I, "spot")
        w0 = walk(m, "aperture at true centre")
        out["G_walk_at_centre_px"] = w0
        if gs0 is not None:
            for dx, dy, lab in ((0.05, 0.0, "+x"), (0.0, 0.05, "+y"), (-0.05, 0.0, "-x")):
                try:
                    defl.gun_shift = Point(gs0.x + dx, gs0.y + dy)
                except Exception as ex:
                    print(f"   gun shift NOT writable: {ex}")
                    break
                centre_spot(m, SPOT_I, f"gun shift {lab} 0.05")
                out[f"G_walk_gs{lab}"] = walk(m, f"gun shift {lab} 0.05")
                defl.gun_shift = gs0
    finally:
        try:
            if gs0 is not None:
                defl.gun_shift = gs0
            m.optics.intensity = i0
            c2.position = ap0
            defl.beam_shift = bs0
            mag.value = mag0
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=0.0, a=0.0, b=0.0))
        except Exception as ex:
            print("could not reset:", ex)
    print(f"\nSUMMARY {json.dumps(out, default=float)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
