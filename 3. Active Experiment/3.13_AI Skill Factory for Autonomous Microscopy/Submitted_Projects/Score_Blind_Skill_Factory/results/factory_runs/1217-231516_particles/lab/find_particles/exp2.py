import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io as skio

OUT = "results/factory_runs/1217-231516_particles/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
with twin(slot=17) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    i0 = o.intensity
    print("intensity", i0)
    try:
        print("spot", o.spot_size_index)
    except Exception as e:
        print("spot err", e)
    try:
        print("conv", o.convergence_angle)
    except Exception as e:
        print("conv err", e)
    for k in ("intensity_limits", "beam_diameter_limits"):
        try:
            print(k, getattr(o, k))
        except Exception as e:
            print(k, "err", repr(e)[:100])

    def snap(n=256, t=0.2):
        d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t).data.astype(float)
        return d

    base = i0
    vals = [i0 * f for f in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)] if i0 else [0, .1, .2, .3, .5, .7, 1.0]
    for v in vals:
        try:
            o.intensity = float(v)
        except Exception as e:
            print("set err", v, repr(e)[:120]); continue
        d = snap()
        lit = (d > 0.5 * d.max()).mean()
        print("I=%.4f  max=%.3g mean=%.3g std=%.3g lit=%.3f  corner=%.3g centre=%.3g" % (
            o.intensity, d.max(), d.mean(), d.std(), lit, d[:20, :20].mean(), d[118:138, 118:138].mean()))
