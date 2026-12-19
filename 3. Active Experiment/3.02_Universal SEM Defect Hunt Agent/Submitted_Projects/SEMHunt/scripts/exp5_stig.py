"""Practice: measure the astigmatism of a server run with Scope.stigmate(); time frames at several resolutions."""
import sys, json, time
import numpy as np
from lab import open_run, preview
from semhunt.scope import Scope
from semhunt import physics as ph
task, spec, x, z, y, mag = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
t = open_run(task, tag="exp5", fresh="--keep" not in sys.argv)
sc = Scope(t, ph.INSULATION[spec])
hv = sc.quiet_hv(mag, 5, 3e-6)
a = time.monotonic(); sc.prepare(x, z, mag, y=y, spot=5, dwell=3e-6, hv=hv); b = time.monotonic()
f = sc.grab("before"); preview(f.img, str(t.out / "before.png"))
r = sc.stigmate(); c = time.monotonic()
print("prepare %.2f s  stigmate %.2f s" % (b - a, c - b), "A0", r.get("A0"), "cost", r.get("cost"), "modes", r.get("modes"), "c_px", r["c_px"])
g = sc.grab("after"); preview(g.img, str(t.out / "after.png"))
r2 = sc.stigmate(h=0.15)
print("second pass residual estimate", np.array(r2.get("A0")) + np.array([t.controls["stigX"], t.controls["stigY"]]) if False else r2.get("A0"), "stig now", t.controls["stigX"], t.controls["stigY"])
for res in ("1024x768", "512x384", "256x192"):
    t.set(res=res)
    ts = []
    for _ in range(3):
        q = time.monotonic(); fr = sc.grab("timing " + res); ts.append(time.monotonic() - q)
    print(res, fr.img.shape, "grab s", np.round(ts, 2), "frameTime", t.ro.get("frameTime"))
print("run", t.server_run); print(t.out)
