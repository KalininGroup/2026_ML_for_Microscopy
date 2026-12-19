"""C2-aperture probe (no LLM): measure the facts a center_c2_aperture skill needs, before Claude writes one.

    python factory_zava/factory/probes/c2_probe.py --seed 1

Uses the twin's ground truth (allowed for the factory, never for a skill). The C2 aperture is centred at the
EUCENTRIC HEIGHT, so the probe first brings the stage there (with the true error, which a skill would instead get
by running the eucentric_height procedure first). Then:
  H. Does the height matter? Beam disc (centre, radius) over the condenser range, at the start Z and at eucentric.
  N. Noise: 3 identical images of the focused spot and of the spread disc, nothing changed.
  A. Response to the C2 aperture: +2 µm steps in x and y: how far the spread disc and the spot move (2x2 matrix),
     and how the true misalignment number changes (pass line < 0.01 = 0.2 µm of aperture position).
  B. Response to the beam shift: +0.1 µm steps in x and y: how far the spot moves.
About 3-4 minutes. Puts intensity, aperture, beam shift and Z back at the end.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the factory folder (paths.py)
from paths import MLM3 as ROOT, OUT  # noqa: E402,F401  (ROOT = MLM3_Challenges, next to the team repo)
from mlm3 import skills  # noqa: E402
from autoscript_tem_microscope_client.enumerations import CameraType  # noqa: E402
from autoscript_tem_microscope_client.structures import Point, StagePosition  # noqa: E402

SIZE, EXPO = 256, 0.05


def truth(m):
    t = skills.metrics(m)
    return {"c2": t.get("c2Aperture"), "eu_um": t.get("eucentricZ_um"), "beamShift": t.get("beamShift")}


def disc(m):
    """Lit area on the camera: centre (px, from the image centre, x right, y down), radius (px), clipped flag."""
    a = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, SIZE, EXPO).data, dtype=float)
    peak = float(np.percentile(a, 99.95))
    floor = float(np.percentile(a, 5))
    if peak <= floor * 1.5 + 5:
        return {"c": None, "r": 0.0, "clipped": False, "peak": peak, "floor": floor}
    mask = a > floor + 0.25 * (peak - floor)
    ys, xs = np.nonzero(mask)
    n = a.shape[0]
    c = np.array([xs.mean() - (n - 1) / 2, ys.mean() - (n - 1) / 2])
    clipped = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    return {"c": c, "r": float(np.sqrt(mask.sum() / np.pi)), "clipped": clipped, "peak": peak, "floor": floor}


def fmt(d):
    if d["c"] is None:
        return f"no beam (peak {d['peak']:.0f}, floor {d['floor']:.0f})"
    return (f"centre ({d['c'][0]:+7.2f},{d['c'][1]:+7.2f}) px  r {d['r']:6.1f} px"
            f"{'  CLIPPED by the image edge' if d['clipped'] else ''}  peak {d['peak']:.0f}")


def sweep(m, levels):
    rows = []
    for v in levels:
        m.optics.intensity = float(v)
        d = disc(m)
        rows.append((float(v), d))
        print(f"   intensity {v:.2f}: {fmt(d)}")
    return rows


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--seed", type=int, default=1)
    ap_.add_argument("--port", type=int, default=7524)
    a = ap_.parse_args()
    t_start = time.time()
    m = skills.connect(a.port)
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    skills.prepare(m, "center_c2_aperture", a.seed)
    c2 = m.optics.aperture_mechanisms.C2
    defl = m.optics.deflectors
    i0, ap0, bs0 = float(m.optics.intensity), c2.position, defl.beam_shift
    p = m.specimen.stage.position
    x0, y0, z0 = float(p.x or 0), float(p.y or 0), float(p.z or 0)
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, SIZE, EXPO)
    px = float(img.metadata.binary_result.pixel_size.x)
    t0 = truth(m)
    print(f"seed {a.seed}: mag {m.optics.magnification.value.nominal:.0f}x, pixel {px*1e9:.1f} nm ({SIZE} px, field "
          f"{px*SIZE*1e6:.2f} µm), intensity {i0:.3f}")
    print(f"   C2 position ({ap0.x*1e6:+.2f}, {ap0.y*1e6:+.2f}) µm, beam shift ({bs0.x*1e6:+.3f}, {bs0.y*1e6:+.3f}) µm")
    print(f"   TRUE: C2 misalignment {t0['c2']}, height error {t0['eu_um']:+.2f} µm, beam-shift error {t0['beamShift']}")
    levels = np.round(np.linspace(0.0, 1.0, 11), 2)
    out = {"seed": a.seed, "start_truth": t0}
    try:
        # ---------- H. height: start Z, then eucentric
        print(f"\nH1. Beam disc vs intensity at the START height (error {t0['eu_um']:+.2f} µm):")
        h1 = sweep(m, levels)
        z_eu = z0 - t0["eu_um"] * 1e-6
        m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=z_eu, a=0.0, b=0.0))
        print(f"\nH2. Same at the EUCENTRIC height (error now {truth(m)['eu_um']:+.3f} µm):")
        h2 = sweep(m, levels)
        diffs = [float(np.hypot(*(d1["c"] - d2["c"]))) for (_, d1), (_, d2) in zip(h1, h2)
                 if d1["c"] is not None and d2["c"] is not None]
        if diffs:
            print(f"   disc centre moved by up to {max(diffs):.2f} px between the two heights")
        good = [(v, d) for v, d in h2 if d["c"] is not None]
        spot_i = min(good, key=lambda t: t[1]["r"])[0]
        spread = [(v, d) for v, d in good if not d["clipped"]]
        spread_i = max(spread, key=lambda t: t[1]["r"])[0] if spread else spot_i
        print(f"   -> smallest spot at intensity {spot_i:.2f}; largest unclipped disc at {spread_i:.2f}")
        out["H"] = {"max_centre_change_px": max(diffs) if diffs else None, "spot_i": spot_i, "spread_i": spread_i}

        # ---------- N. noise
        print("\nN. Three identical images, nothing changed:")
        for name, v in (("spot", spot_i), ("spread", spread_i)):
            m.optics.intensity = v
            cs = [disc(m)["c"] for _ in range(3)]
            cs = [c for c in cs if c is not None]
            sd = float(np.max(np.std(cs, axis=0))) if len(cs) > 1 else float("nan")
            print(f"   {name:6s} (intensity {v:.2f}): centres " + "; ".join(f"({c[0]:+.2f},{c[1]:+.2f})" for c in cs)
                  + f"  -> spread {sd:.3f} px")
            out[f"N_{name}_px"] = sd

        # ---------- A. aperture response
        step = 2e-6
        print(f"\nA. C2 aperture moved by +{step*1e6:.0f} µm in x, then in y (from its start position):")
        cols_spread, cols_spot = [], []
        m.optics.intensity = spread_i; s0 = disc(m)["c"]
        m.optics.intensity = spot_i; p0 = disc(m)["c"]
        print(f"   start: true misalignment {truth(m)['c2']}")
        for dx, dy, lab in ((step, 0.0, "x"), (0.0, step, "y")):
            c2.position = Point(ap0.x + dx, ap0.y + dy)
            rb = c2.position
            m.optics.intensity = spread_i; s1 = disc(m)["c"]
            m.optics.intensity = spot_i; p1 = disc(m)["c"]
            tr = truth(m)["c2"]
            ds = (s1 - s0) if s1 is not None and s0 is not None else None
            dp = (p1 - p0) if p1 is not None and p0 is not None else None
            print(f"   +{lab}: read back ({rb.x*1e6:+.2f},{rb.y*1e6:+.2f}) µm; spread disc moved "
                  f"{'n/a' if ds is None else f'({ds[0]:+.2f},{ds[1]:+.2f}) px'}; spot moved "
                  f"{'n/a' if dp is None else f'({dp[0]:+.2f},{dp[1]:+.2f}) px'}; true misalignment {tr}")
            cols_spread.append(ds); cols_spot.append(dp)
            c2.position = ap0
        if all(c is not None for c in cols_spread):
            J = np.column_stack(cols_spread) / (step * 1e6)
            print(f"   spread-disc response (px per µm of aperture): [[{J[0,0]:+.3f} {J[0,1]:+.3f}] [{J[1,0]:+.3f} {J[1,1]:+.3f}]]")
            out["A_spread_px_per_um"] = J.tolist()

        # ---------- B. beam-shift response
        bstep = 0.1e-6
        print(f"\nB. Beam shift moved by +{bstep*1e6:.1f} µm in x, then in y (spot at intensity {spot_i:.2f}):")
        m.optics.intensity = spot_i
        q0 = disc(m)["c"]
        cols = []
        for dx, dy, lab in ((bstep, 0.0, "x"), (0.0, bstep, "y")):
            defl.beam_shift = Point(bs0.x + dx, bs0.y + dy)
            q1 = disc(m)["c"]
            d = (q1 - q0) if q1 is not None and q0 is not None else None
            print(f"   +{lab}: spot moved {'n/a' if d is None else f'({d[0]:+.2f},{d[1]:+.2f}) px'}")
            cols.append(d)
            defl.beam_shift = bs0
        if all(c is not None for c in cols):
            Jb = np.column_stack(cols) / (bstep * 1e6)
            print(f"   spot response (px per µm of beam shift): [[{Jb[0,0]:+.2f} {Jb[0,1]:+.2f}] [{Jb[1,0]:+.2f} {Jb[1,1]:+.2f}]]")
            out["B_spot_px_per_um"] = Jb.tolist()
    finally:
        try:
            m.optics.intensity = i0
            c2.position = ap0
            defl.beam_shift = bs0
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=0.0, a=0.0, b=0.0))
        except Exception as ex:
            print("could not reset:", ex)
    print(f"\nSUMMARY {json.dumps(out, default=float)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
