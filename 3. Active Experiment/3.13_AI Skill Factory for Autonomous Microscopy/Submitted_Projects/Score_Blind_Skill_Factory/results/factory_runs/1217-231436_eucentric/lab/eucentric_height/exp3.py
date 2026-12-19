import math, time, json, sys
import numpy as np
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from helpers import xshift, grab, set_mag

sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"

with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "eucentric_height", 7)
    o = m.optics
    for name in ("intensity", "beam_diameter", "illumination_mode", "probe_mode"):
        try:
            print(name, getattr(o, name))
        except Exception as e:
            print(name, "ERR", str(e)[:80])
    # image stats vs intensity at 3 mags
    for mag in (98000, 28500, 14000):
        set_mag(m, mag)
        try:
            i0 = o.intensity
        except Exception:
            i0 = None
        for val in (0.0, 0.25, 0.5, 0.75, 1.0):
            try:
                o.intensity = val
            except Exception as e:
                print("set intensity ERR", str(e)[:80]); break
            im, px = grab(m)
            try:
                bd = o.beam_diameter
            except Exception:
                bd = None
            print("mag %d int %.2f -> read %.3f bd %s  mean %.2f std %.2f max %.1f p1 %.2f" % (
                mag, val, o.intensity, bd, im.mean(), im.std(), im.max(), np.percentile(im, 1)))
            plt.imsave(OUT + "e3_m%d_i%d.png" % (mag, int(val * 100)), im, cmap="gray")
    # tilt shift test with whichever looks like a spread beam: print for mag 28500 and 14000, intensity values 0.5,1.0
    for mag in (28500, 14000):
        set_mag(m, mag)
        for val in (0.0, 1.0):
            o.intensity = val
            for z_um in (0.0, 30.0):
                m.specimen.stage.absolute_move(StagePosition(z=z_um * 1e-6))
                err = sk.metrics(m)["eucentricZ_um"]
                ims = {}
                for a in (-3.0, 3.0):
                    m.specimen.stage.absolute_move(StagePosition(a=math.radians(a)))
                    ims[a], px = grab(m)
                m.specimen.stage.absolute_move(StagePosition(a=0.0))
                sh, pk = xshift(ims[-3.0], ims[3.0])
                print("mag %d int %.1f z=%4.1f err=%7.3f px=%.3g nm shift px %s  um %s peak %.3f expected_dy_um %.3f" % (
                    mag, val, z_um, err, px * 1e9, np.round(sh, 2), np.round(sh * px * 1e6, 4), pk,
                    2 * err * math.sin(math.radians(3))))
