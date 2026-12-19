"""Factory experiment E1: beam-tilt image shift vs. true defocus (uses twin truth, factory only)."""
import time, sys, json
sys.path.insert(0, "/Users/fabijanpitlovic/Documents/mic-hackathon-3/mlm3-agents/EDMORE/vendor/talos-twin")
from twin import *
from tem_twin3.autofunctions import image_shift
from autoscript_tem_microscope_client.structures import Point
m = connect()
t0 = time.time(); params, tr = bench.prepare(m, "tem_autofocus", 1); print("prepare %.1f" % (time.time() - t0), flush=True)
d0, px, dt = grab(m, 512); print("img dt %.1f px %.3g" % (dt, px), flush=True)
df_true = truth(m)["defocus_nm"]; print("true df", df_true, "lens", m.optics.focusing.tem.defocus, flush=True)
bt0 = m.optics.deflectors.beam_tilt; print("bt0", bt0.x, bt0.y)
tilt = 5e-3
for ax in ("x", "y"):
    ims = []
    for s in (+1, -1):
        p = Point(bt0.x + (s * tilt if ax == "x" else 0), bt0.y + (s * tilt if ax == "y" else 0))
        m.optics.deflectors.beam_tilt = p
        d, px, dt = grab(m, 512); ims.append(d)
    m.optics.deflectors.beam_tilt = bt0
    sx, sy = image_shift(ims[1], ims[0])
    print(ax, "shift px", sx, sy, "nm", sx * px * 1e9, sy * px * 1e9, "pred df*2t nm", df_true * 2 * tilt, "dt %.1f" % dt, flush=True)
