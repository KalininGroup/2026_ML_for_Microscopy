"""exp 1 (loop2/try1): what do rods look like at several defocus values; print one truth dict; save crops with truth."""
import sys, json, math, pickle
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
out = {}
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    print(len(ps)); print(ps[0]);
    rods = [p for p in ps if "L" in p["size_nm"]]
    print("rods", len(rods), rods[0])
    out["ps"] = ps
    # illumination
    o = m.optics
    print("intensity0", o.intensity, "defocus0", o.focusing.tem.defocus)
    for it in (0.457, 0.55, 0.5771):
        o.intensity = it
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
        d = np.asarray(im.data, float)
        print(it, (d > 0.3 * np.percentile(d, 99)).mean(), d.mean())
    imgs = {}
    for df in (0.0, -0.5, -1.5, -3.0):
        o.focusing.tem.defocus = df * 1e-6
        t = 1.0
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, t)
        imgs[df] = np.asarray(im.data, float)
        px = float(im.metadata.binary_result.pixel_size.x)
        print("df", df, "px", px, imgs[df].mean(), imgs[df].std(), sk.metrics(m)["defocus_nm"])
    out["imgs"] = imgs; out["px"] = px; out["off"] = (ox, oy); out["centre"] = (cx, cy); out["params"] = params
pickle.dump(out, open(LAB + "e1_%d.pkl" % seed, "wb"))
