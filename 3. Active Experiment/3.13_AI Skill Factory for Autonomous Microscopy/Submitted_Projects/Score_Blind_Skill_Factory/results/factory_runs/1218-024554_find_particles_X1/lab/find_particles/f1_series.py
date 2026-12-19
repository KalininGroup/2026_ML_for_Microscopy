"""f1: through-focus series at the start tile (1024 px, 1 s) for given seeds; saves images + truth + true defocus."""
import sys, json, math, pickle
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        out = {}
        params, truth = sk.prepare(m, "find_particles", seed)
        print(seed, params, truth)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        out["ps"] = ps
        o = m.optics
        o.intensity = 0.5771
        imgs = {}; true_df = {}
        for df in (-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
            o.focusing.tem.defocus = df * 1e-6
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
            imgs[df] = np.asarray(im.data, float)
            px = float(im.metadata.binary_result.pixel_size.x)
            true_df[df] = sk.metrics(m)["defocus_nm"]
            d = imgs[df]
            print("seed", seed, "rel df", df, "true df nm", round(true_df[df], 1), "mean", round(d.mean()), "std", round(d.std(), 1))
        o.focusing.tem.defocus = 0.0
        out["imgs"] = imgs; out["px"] = px; out["off"] = (ox, oy); out["centre"] = (cx, cy); out["params"] = params
        out["true_df"] = true_df
        pickle.dump(out, open(LAB + "f1_%d.pkl" % seed, "wb"))
