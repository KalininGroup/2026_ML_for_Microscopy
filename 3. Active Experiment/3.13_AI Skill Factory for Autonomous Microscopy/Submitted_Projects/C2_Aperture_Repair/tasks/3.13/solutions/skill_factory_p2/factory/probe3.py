"""Factory experiment E2: alpha-tilt image shift vs. true eucentric error (uses twin truth, factory only)."""
import time, sys, json, math
sys.path.insert(0, "/Users/fabijanpitlovic/Documents/mic-hackathon-3/mlm3-agents/EDMORE/vendor/talos-twin")
from twin import *
from tem_twin3.autofunctions import image_shift
from autoscript_tem_microscope_client.structures import StagePosition
m = connect()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
params, tr = bench.prepare(m, "eucentric_height", seed)
T = truth(m); p = m.specimen.stage.position
print("truth zE_um", T["eucentricZ_um"], "defocus", T["defocus_nm"], "stage z um", p.z * 1e6, "lens df", m.optics.focusing.tem.defocus, flush=True)
mags = list(m.optics.magnification.available_values)
print("mags", [v.nominal for v in mags][:40], flush=True)
for nominal in (5700, 20000):
    m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))
    ims = []
    for a in (+3, -3):
        m.specimen.stage.absolute_move(StagePosition(a=math.radians(a)))
        d, px, dt = grab(m, 512); ims.append(d)
    m.specimen.stage.absolute_move(StagePosition(a=0.0))
    sx, sy = image_shift(ims[1], ims[0])
    print(nominal, "px nm %.2f" % (px * 1e9), "shift px", round(sx, 2), round(sy, 2), "nm", round(sx * px * 1e9, 1), round(sy * px * 1e9, 1),
          "pred 2 zE sin3 nm", round(2 * T["eucentricZ_um"] * 1000 * math.sin(math.radians(3)), 1), "dt %.1f" % dt, flush=True)
