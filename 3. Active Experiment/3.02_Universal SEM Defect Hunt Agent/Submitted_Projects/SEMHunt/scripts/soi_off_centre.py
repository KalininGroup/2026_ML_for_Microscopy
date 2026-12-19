"""Offline: particle center estimators on saved final frames vs truth. Usage: soi_off_center.py rundir:frame:tx:tz ..."""
import sys, json
import numpy as np
from PIL import Image
sys.path.insert(0, "src")
from semhunt.scope import Frame
from semhunt import physics as ph
from semhunt.solvers import gap_particle as gp
for arg in sys.argv[1:]:
    run, fr, tx, tz = arg.split(":"); tx, tz = float(tx), float(tz)
    a = np.array(Image.open(f"{run}/frames/{fr}.png")).astype(np.float32)
    c = json.load(open(f"{run}/frames/{fr}.json"))["controls"]
    pix = ph.DISPLAY_W_M / c["mag"] / a.shape[1] * 1e6 * ph.field_scale(c["wd"], c["focus"])
    f = Frame(a, c["stageX"] * 1e6, c["stageY"] * 1e6, pix, c["mag"])
    x0, z0 = f.center
    p = gp.locate_in_final(f, x0, z0)
    q = gp.particle_center(f, p["u"], p["v"])
    print(f"{run.split('/')[-1][:30]} {fr} pix {pix:.4f} old err ({p['x']-tx:+.3f},{p['z']-tz:+.3f}) d {p['d']:.3f} | new err ({q['x']-tx:+.3f},{q['z']-tz:+.3f}) d {q['d']:.3f}")
