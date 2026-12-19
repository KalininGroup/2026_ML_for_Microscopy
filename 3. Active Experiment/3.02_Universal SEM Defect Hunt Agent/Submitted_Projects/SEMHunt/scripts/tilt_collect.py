"""Tilted-wall frames from server sandbox sessions, with the truth from the local page built on the same seed.

    python scripts/tilt_collect.py soimems|photonic <seed a>-<seed b> <out folder>

Why: at 45 degrees the server's renderer differs from the public page above about 10 000 x (stripes 15.6 nm apart
near every wall, Dec 16), so estimators for the two height tasks are fitted on the server's own frames. Nothing is
submitted. One .npz per seed: for every frame the eight column-block profiles across the edges (um_tilt.
block_profiles), their origin, the frame's pixel, center row and stage position, and what the frame was aimed at."""
import sys, os, math, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from plab import PAGE
from semhunt import client as cl, physics as ph
from semhunt.instrument import Limits, Tracked
from semhunt.pagesim.page import PageSim
from semhunt.scope import Scope
from semhunt.trace import Trace
from semhunt.solvers import um_tilt as ut, _soimems as so

kind, seeds, out = sys.argv[1], sys.argv[2], sys.argv[3]
lo, hi = (int(v) for v in seeds.split("-"))
os.makedirs(out, exist_ok=True)
SROT = math.radians(ut.SROT_DEG)


def shot(sc, D, name, x, z, y, mag, det, stig, levels, frames=1.0):
    f, _, _ = ut._edge_view(sc, x, z, y, mag, det, stig, name, frames=frames, **levels)
    ps, n0 = ut.block_profiles(f, SROT)
    D[name + "/ps"], D[name + "/meta"] = ps.astype(np.float32), np.array([n0, f.pix, f.cv, f.sy, f.sx, mag, y, z, x, float(sc.t.controls["hv"])])
    return f


def mems(sc, D):
    f0, geo = ut._overview(sc)
    wall = ut.north_wall(f0, geo)
    sc.goto(geo["bb"][0], geo["cz"], mag=ut.MAG_MEMS_STIG, y=so.Y_MID, wd=ut.WD, spot=ut.SPOT, dwell=ut.DWELL, hv=sc.quiet_hv(ut.MAG_MEMS_STIG, ut.SPOT, ut.DWELL), detector="etd")
    st = so.stigmate(sc, apply=False); stig = dict(st.get("set") or {})
    fc = shot(sc, D, "coarse", wall["x"], wall["z"], ut.MEMS_Y0, ut.MAG_COARSE, "bse", stig, ut.MEMS_LEVELS)
    cw = ut.coarse_wall(fc, SROT, ut.MEMS_Y0)
    z1 = wall["z"] + (cw["foot_um"] - ut.MEMS_Y0 * math.sin(ut.TILT)) / math.cos(ut.TILT)
    t0 = (cw["foot_um"] - cw["top_um"]) / math.sin(ut.TILT)
    D["info"] = np.array([t0, z1, wall["x"], wall["z"], float(cw["floor"]), float(bool(st.get("ok")))])
    k = 0
    for det in ("bse", "inlens"):
        for mag in (5000.0, 8000.0, 12000.0):
            for rep, dz in enumerate((0.0, 0.043)):
                k += 1
                for what, y in (("top", t0), ("foot", 0.0)):
                    shot(sc, D, f"{det}_{int(mag)}_{rep}_{what}", wall["x"] + 4.0 * k, z1 + dz, y, mag, det, stig, ut.MEMS_LEVELS)


def photonic(sc, D):
    px, pz, py = ut.PIC_PAD
    sc.prepare(px, pz, ut.MAG_PIC_STIG, y=py, detector="inlens", spot=ut.SPOT, dwell=ut.DWELL, wd=ut.WD, hv=sc.quiet_hv(ut.MAG_PIC_STIG, ut.SPOT, ut.DWELL), **ut.PIC_LEVELS)
    st = so.stigmate(sc, apply=False)
    if not st.get("ok"):
        sc.goto(px + 12.0, pz + 12.0); st = so.stigmate(sc, apply=False)
    stig = dict(st.get("set") or {})
    D["info"] = np.array([float(bool(st.get("ok")))])
    k = 0
    for det in ("inlens", "bse"):
        for mag in (6000.0, 10000.0, 16000.0):
            for rep, dz in enumerate((0.0, 0.043)):
                k += 1
                shot(sc, D, f"clad_{det}_{int(mag)}_{rep}", ut.PIC_CLAD[0] + 2.5 * k, ut.PIC_CLAD[1] + dz, 0.8, mag, det, stig, ut.PIC_LEVELS)
        for mag in (10000.0, 16000.0, 28000.0):
            for rep, dz in enumerate((0.0, 0.043)):
                k += 1
                shot(sc, D, f"block_{det}_{int(mag)}_{rep}", ut.PIC_BLOCK[0] - 16.0 + 2.5 * (k % 12), ut.PIC_BLOCK[1] + dz, 0.225, mag, det, stig, ut.PIC_LEVELS)


c = cl.connect()
c.close_stale_sandboxes()
with PageSim(PAGE) as sim:
    for seed in range(lo, hi + 1):
        path = os.path.join(out, f"{kind}_{seed}.npz")
        if os.path.exists(path):
            continue
        sim.configure({"specimen": kind, "seed32": seed, "dust": 1, "defects": []})
        truth = {k: float(v) for k, v in sim.metrics()["truth"].items() if isinstance(v, (int, float))}
        s = None
        for go in range(4):
            try:
                s = c.sandbox(kind, seed); break
            except Exception as e:
                print("sandbox:", type(e).__name__, str(e)[:100], flush=True); time.sleep(5)
                try: c.close_stale_sandboxes()
                except Exception: pass
        if s is None:
            continue
        D, t0 = {"truth": np.array(json.dumps(truth))}, time.time()
        try:
            s.wait(0.3)
            ch = {"id": "collect", "specimen": kind, "timing": "wall", "budget": {"time": 900.0, "actions": 175, "attempts": 1}, "start": {"controls": s.get()}}
            t = Tracked(s, Limits.from_challenge(ch), Trace(None), timing="wall")
            sc = Scope(t, ph.INSULATION[kind]); t.state()
            (mems if kind == "soimems" else photonic)(sc, D)
            np.savez_compressed(path, **D)
            print(kind, seed, "frames", sum(1 for k in D if k.endswith("/ps")), "in %.0f s" % (time.time() - t0), {k: truth[k] for k in ("device_t", "backside", "box_t", "cladding_t", "wg_t") if k in truth}, flush=True)
        except Exception as e:
            print(kind, seed, "failed:", type(e).__name__, str(e)[:200], flush=True)
        finally:
            try: s.close()
            except Exception as e: print("close:", e)
