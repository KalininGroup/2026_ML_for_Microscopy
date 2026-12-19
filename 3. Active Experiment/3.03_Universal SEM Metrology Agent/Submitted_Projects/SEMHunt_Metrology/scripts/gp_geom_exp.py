"""Is the gap particle drawn where the page says it is? Perfect column, stage on the truth point, centroid of the particle."""
import sys, math, json
import numpy as np
from plab import PAGE, setup, frame
from semhunt.pagesim.page import PageSim
from semhunt.scope import Frame
from semhunt.solvers import gap_particle as gp
from semhunt import physics as ph

Z = [0.0, 0.0]
with PageSim(PAGE) as sim:
    for seed in range(801, 809):
        ch = setup(sim, "gap-particle", seed, dust=0.0, hidden={"A0": Z, "P0": Z, "SC0": Z, "G0": Z, "GS0": Z, "gunAligned": True}, astig=(0.0, 0.0))
        at = ch["truth"]["defects"][0]["at"]
        row = []
        for name, kw in (("inlens wd30", dict(detector="inlens", wd=0.03, spot=1)), ("bse wd30", dict(detector="bse", wd=0.03, spot=1)),
                         ("inlens wd8 spot3", dict(detector="inlens", wd=0.008, spot=3)), ("inlens wd30 y=0", dict(detector="inlens", wd=0.03, spot=1, y=0.0)),
                         ("inlens wd30 off-center", dict(detector="inlens", wd=0.03, spot=1, off=2.0))):
            y = kw.pop("y", 0.3); off = kw.pop("off", 0.0)
            mag = 0.127 / (0.0135e-6 * 1024)
            sim.set(**dict(tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, stageX=-(at[0] + off) * 1e-6, stageY=-(at[2] + 0.7 * off) * 1e-6, focus=kw["wd"] - (82.0 + y) * 1e-6,
                         hv=2000.0, dwell=1e-5, contrast=22.0, brightness=-4.0, res="1024x768", mag=mag, stigX=0.0, stigY=0.0, **kw))
            sim.wait(0.3)
            img = np.asarray(frame(sim)).astype(np.float32)
            c = sim.get() if hasattr(sim, "get") else None
            f = Frame(img, -(at[0] + off), -(at[2] + 0.7 * off), 0.0135, mag, {})
            u0, v0 = f.uv(at[0], at[2])
            q = gp.particle_center(f, float(u0), float(v0))
            row.append("%s %+.4f %+.4f" % (name, q["x"] - at[0], q["z"] - at[2]) if q else name + " none")
        print(seed, " | ".join(row), flush=True)
