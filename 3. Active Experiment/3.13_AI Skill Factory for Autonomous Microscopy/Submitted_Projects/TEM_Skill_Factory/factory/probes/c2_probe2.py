"""C2-aperture probe 2 (no LLM): find conditions where the beam disc is fully visible, and check the method.

    python factory_zava/factory/probes/c2_probe2.py --seed 1

Probe 1 showed: at 20000x the beam is larger than the 3 µm field at most intensities (no edge = no centre), and
near crossover (intensity ~0.4-0.6) the spot sat at the image edge (the beam shift is misaligned too). This probe,
at the eucentric height (set with the twin's truth; a skill must do eucentric_height itself first):
  S. Sweeps intensity 0.30-0.70 in fine steps at 3 magnifications: where is the disc fully inside the image?
  C. Centres the focused spot with the beam shift (a measured 2x2 response, like a skill would do).
  A. Moves the C2 aperture by +2 µm in x and y with a SPREAD disc (on both sides of crossover): disc movement.
  T. From the truth, moves the aperture to its true centre and checks the skill's goal: the disc centre no longer
     moves between spot and spread (and the bench's misalignment number is below 0.01).
About 4-5 minutes. Puts intensity, aperture, beam shift, magnification and Z back at the end.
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

SIZE, EXPO = 512, 0.05
LEVELS = np.round(np.arange(0.30, 0.701, 0.025), 3)


def c2_truth(m):
    return float(skills.metrics(m).get("c2Aperture") or 0.0)


def disc(m):
    """Beam disc on the camera: centre (px from the image centre, x right, y down), radius (px), clipped, size."""
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, SIZE, EXPO)
    a = np.asarray(img.data, dtype=float)
    peak, floor = float(np.percentile(a, 99.95)), float(np.percentile(a, 5))
    n = a.shape[0]
    if peak <= floor * 1.5 + 5:
        return {"c": None, "r": 0.0, "clipped": False, "n": n, "px": float(img.metadata.binary_result.pixel_size.x)}
    mask = a > floor + 0.25 * (peak - floor)
    ys, xs = np.nonzero(mask)
    clipped = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    return {"c": np.array([xs.mean() - (n - 1) / 2, ys.mean() - (n - 1) / 2]), "r": float(np.sqrt(mask.sum() / np.pi)),
            "clipped": clipped, "n": n, "px": float(img.metadata.binary_result.pixel_size.x)}


def fmt(d):
    if d["c"] is None:
        return "no beam in view"
    return (f"centre ({d['c'][0]:+7.1f},{d['c'][1]:+7.1f}) px  r {d['r']:5.1f} px "
            f"({d['r'] / (d['n'] / 2):.2f} of half-field){'  CLIPPED' if d['clipped'] else '  fully visible'}")


def at(m, i):
    m.optics.intensity = float(i)
    return disc(m)


def centre_spot(m, spot_i, label):
    """Bring the focused spot to the image centre with the beam shift (measured 2x2 response, 3 Newton steps)."""
    defl = m.optics.deflectors
    d0 = at(m, spot_i)
    if d0["c"] is None:
        print(f"   [{label}] spot not in view: cannot centre it")
        return None
    step = 20 * d0["px"]                      # a 20-pixel probe step in metres
    bs = defl.beam_shift
    cols = []
    for dx, dy in ((step, 0.0), (0.0, step)):
        defl.beam_shift = Point(bs.x + dx, bs.y + dy)
        d1 = disc(m)
        cols.append((d1["c"] - d0["c"]) / step if d1["c"] is not None else np.array([np.nan, np.nan]))
        defl.beam_shift = bs
    J = np.column_stack(cols)
    if not np.isfinite(J).all() or abs(np.linalg.det(J)) < 1e-6:
        print(f"   [{label}] beam-shift response unclear: {J}")
        return None
    c = d0["c"]
    for _ in range(3):
        u = np.linalg.solve(J, c)
        b = defl.beam_shift
        defl.beam_shift = Point(b.x - u[0], b.y - u[1])
        c = disc(m)["c"]
        if c is None or np.hypot(*c) < 0.5:
            break
    print(f"   [{label}] spot centred with beam shift: now ({c[0]:+.2f},{c[1]:+.2f}) px; "
          f"response {J[0,0]*1e-6:+.1f} {J[0,1]*1e-6:+.1f} / {J[1,0]*1e-6:+.1f} {J[1,1]*1e-6:+.1f} px per µm")
    return J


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
    c2, defl, mag = m.optics.aperture_mechanisms.C2, m.optics.deflectors, m.optics.magnification
    i0, ap0, bs0, mag0 = float(m.optics.intensity), c2.position, defl.beam_shift, mag.value
    p = m.specimen.stage.position
    x0, y0, z0 = float(p.x or 0), float(p.y or 0), float(p.z or 0)
    eu = float(skills.metrics(m)["eucentricZ_um"])
    m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=z0 - eu * 1e-6, a=0.0, b=0.0))
    mags = sorted(mag.available_values, key=lambda v: v.nominal)
    print(f"seed {a.seed}: C2 misalignment {c2_truth(m):.4f} (pass < 0.01 = 0.2 µm), height corrected by {-eu:+.2f} µm "
          f"to eucentric; lowest magnifications: "
          + ", ".join(f"{v.nominal:.0f}x{'(' + str(getattr(v, 'objective_lens_mode', '')) + ')' if getattr(v, 'objective_lens_mode', None) else ''}"
                      for v in mags[:6]))
    out = {"seed": a.seed}
    try:
        # ---------- S. where is the disc fully visible?
        picks = []
        for target in (20_000, 7_300, mags[0].nominal):
            v = min(mags, key=lambda q: abs(np.log(q.nominal / target)))
            if v not in picks:
                picks.append(v)
        best = None
        for v in picks:
            mag.value = v
            d = at(m, i0)
            print(f"\nS. {v.nominal:.0f}x: image {d['n']} px, pixel {d['px']*1e9:.1f} nm, field {d['n']*d['px']*1e6:.2f} µm")
            rows = []
            for i in LEVELS:
                d = at(m, i)
                rows.append((float(i), d))
                print(f"   intensity {i:.3f}: {fmt(d)}")
            vis = [(i, d) for i, d in rows if d["c"] is not None and not d["clipped"]]
            out[f"S_{v.nominal:.0f}x_visible"] = [i for i, _ in vis]
            if len(vis) >= 3 and best is None:
                best = (v, rows)
        if best is None:
            print("\nno magnification with a fully visible disc at 3+ intensities; stopping here")
            return
        v, rows = best
        mag.value = v
        good = [(i, d) for i, d in rows if d["c"] is not None]
        spot_i = min(good, key=lambda t: t[1]["r"])[0]
        vis = [(i, d) for i, d in rows if d["c"] is not None and not d["clipped"]]
        below = [t for t in vis if t[0] < spot_i]
        above = [t for t in vis if t[0] > spot_i]
        spreads = [max(below, key=lambda t: t[1]["r"])[0]] if below else []
        spreads += [max(above, key=lambda t: t[1]["r"])[0]] if above else []
        print(f"\nworking at {v.nominal:.0f}x: spot (smallest) at intensity {spot_i:.3f}; spread discs at {spreads}")
        out.update({"mag": v.nominal, "spot_i": spot_i, "spread_i": spreads})

        # ---------- C. centre the spot
        print("\nC. Centre the focused spot with the beam shift:")
        centre_spot(m, spot_i, "start aperture")

        # ---------- A. aperture response with a spread disc
        step = 2e-6
        print(f"\nA. C2 aperture +{step*1e6:.0f} µm in x, then y; disc movement at the spot and the spread settings:")
        m0 = c2_truth(m)
        conds = [spot_i] + spreads
        base = {i: at(m, i)["c"] for i in conds}
        resp, mt = {}, []
        for dx, dy, lab in ((step, 0.0, "x"), (0.0, step, "y")):
            c2.position = Point(ap0.x + dx, ap0.y + dy)
            mt.append(c2_truth(m))
            moved = []
            for i in conds:
                c = at(m, i)["c"]
                dd = (c - base[i]) if c is not None and base[i] is not None else None
                resp.setdefault(i, []).append(dd)
                moved.append(f"i={i:.3f}: " + ("n/a" if dd is None else f"({dd[0]:+.2f},{dd[1]:+.2f}) px"))
            print(f"   +{lab}: true misalignment {mt[-1]:.4f}; disc moved  " + ";  ".join(moved))
            c2.position = ap0
        for i, cols in resp.items():
            if all(c is not None for c in cols):
                J = np.column_stack(cols) / (step * 1e6)
                print(f"   response at i={i:.3f} (px per µm of aperture): [[{J[0,0]:+.2f} {J[0,1]:+.2f}] [{J[1,0]:+.2f} {J[1,1]:+.2f}]]")
                out[f"A_{i:.3f}"] = J.tolist()

        # ---------- T. true centre: does the method's goal match the bench?
        u = 20.0  # µm per twin unit
        ex = ((mt[0] ** 2 - m0 ** 2) * u * u - (step * 1e6) ** 2) / (2 * step * 1e6)
        ey = ((mt[1] ** 2 - m0 ** 2) * u * u - (step * 1e6) ** 2) / (2 * step * 1e6)
        print(f"\nT. From the truth: aperture is ({ex:+.2f}, {ey:+.2f}) µm off its centre (|{np.hypot(ex, ey):.2f}| µm, "
              f"= {np.hypot(ex, ey)/u:.4f} units, bench says {m0:.4f})")

        def spot_vs_spread(label):
            cs = {i: at(m, i)["c"] for i in conds}
            if any(c is None for c in cs.values()):
                print(f"   [{label}] a disc is out of view")
                return None
            dmax = max(float(np.hypot(*(cs[i] - cs[spot_i]))) for i in spreads) if spreads else float("nan")
            print(f"   [{label}] misalignment {c2_truth(m):.4f}; disc centres: "
                  + "; ".join(f"i={i:.3f} ({c[0]:+.2f},{c[1]:+.2f})" for i, c in cs.items())
                  + f"  -> spread vs spot differ by {dmax:.2f} px")
            return dmax

        before = spot_vs_spread("at the start position")
        c2.position = Point(ap0.x - ex * 1e-6, ap0.y - ey * 1e-6)
        centre_spot(m, spot_i, "true centre")
        after = spot_vs_spread("at the TRUE centre")
        out.update({"T_offset_um": [ex, ey], "T_before_px": before, "T_after_px": after,
                    "T_after_misalignment": c2_truth(m)})
        if before and after is not None:
            print(f"   -> per µm of aperture error the spot-vs-spread difference is about "
                  f"{(before - after) / max(np.hypot(ex, ey), 1e-9):.2f} px; pass line 0.2 µm = about "
                  f"{0.2 * (before - after) / max(np.hypot(ex, ey), 1e-9):.2f} px of difference")
    finally:
        try:
            m.optics.intensity = i0
            c2.position = ap0
            defl.beam_shift = bs0
            mag.value = mag0
            m.specimen.stage.absolute_move(StagePosition(x=x0, y=y0, z=0.0, a=0.0, b=0.0))
        except Exception as ex_:
            print("could not reset:", ex_)
    print(f"\nSUMMARY {json.dumps(out, default=float)}")
    print(f"time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
