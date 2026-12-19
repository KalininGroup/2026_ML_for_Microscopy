"""Top edge of the MEMS window wall at 45 degrees at several magnifications, on the server sandbox or the local page."""
import sys, os, math, json, time, numpy as np
sys.path.insert(0, "scripts")
from PIL import Image
from semhunt import physics as ph
from semhunt.instrument import Limits, Tracked
from semhunt.scope import Scope
from semhunt.trace import Trace
from semhunt.solvers import um_tilt as ut, _soimems as so
where, seed = sys.argv[1], int(sys.argv[2]); mags = [float(m) for m in sys.argv[3].split(",")]
det = sys.argv[4] if len(sys.argv) > 4 else "bse"
OUT = "runs/tp/"; os.makedirs(OUT, exist_ok=True)

def go(inst, start):
    ch = {"id": "probe", "specimen": "soimems", "timing": "wall", "budget": {"time": 600.0, "actions": 150, "attempts": 1}, "start": {"controls": start}}
    t = Tracked(inst, Limits.from_challenge(ch), Trace(None), timing="wall")
    sc = Scope(t, ph.INSULATION["soimems"]); t.state()
    f0, geo = ut._overview(sc); wall = ut.north_wall(f0, geo)
    sc.goto(geo["bb"][0], geo["cz"], mag=ut.MAG_MEMS_STIG, y=so.Y_MID, wd=ut.WD, spot=ut.SPOT, dwell=ut.DWELL, hv=sc.quiet_hv(ut.MAG_MEMS_STIG, ut.SPOT, ut.DWELL), detector="etd")
    st = so.stigmate(sc, apply=False); stig = dict(st.get("set") or {})
    srot = math.radians(ut.SROT_DEG)
    fc, _, _ = ut._edge_view(sc, wall["x"], wall["z"], ut.MEMS_Y0, ut.MAG_COARSE, "bse", stig, "coarse", frames=1.0, **ut.MEMS_LEVELS)
    cw = ut.coarse_wall(fc, srot, ut.MEMS_Y0)
    z1 = wall["z"] + (cw["foot_um"] - ut.MEMS_Y0 * math.sin(ut.TILT)) / math.cos(ut.TILT); t0 = (cw["foot_um"] - cw["top_um"]) / math.sin(ut.TILT)
    print(where, "coarse thickness", round(t0, 3), "stig", stig, flush=True)
    for i, mag in enumerate(mags):
        for kind, y in (("top", t0), ("foot", 0.0)):
            f, _, _ = ut._edge_view(sc, wall["x"] + 3.0 * i, z1, y, mag, det, stig, f"{kind} {mag}", frames=2.0, **ut.MEMS_LEVELS)
            a = f.img.astype(float); lo, hi = np.percentile(a, (0.5, 99.5))
            np.save(OUT + f"{where}_{seed}_{det}_{int(mag)}_{kind}.npy", f.img)
            Image.fromarray((np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)).resize((512, 384)).save(OUT + f"{where}_{seed}_{det}_{int(mag)}_{kind}.png")
            r = ut.fine_edge(f, srot, kind)
            print(where, kind, int(mag), "pix nm %.2f" % (f.pix * 1e3), "hv", sc.t.controls["hv"], "edge", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ("ok", "strength", "from_center_px")}, "row std of row-means %.0f" % np.std(a[:, 150:874].mean(axis=1)), flush=True)

if where == "srv":
    from semhunt import client as cl
    c = cl.connect(); c.close_stale_sandboxes(); s = c.sandbox("soimems", seed)
    try:
        s.wait(0.3); go(s, s.get())
    finally:
        s.close()
else:
    from plab import PAGE, setup
    from semhunt.pagesim.page import PageSim
    with PageSim(PAGE) as sim:
        ch = setup(sim, "tilt-height", seed, dust=1.0, astig=[0.3, 0.5]); go(sim, ch["start"]["controls"])
