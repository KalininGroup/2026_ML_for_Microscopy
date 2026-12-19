import json, math, time, sys, pickle
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import imageio.v3 as iio

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    mags = list(m.optics.magnification.available_values)
    i0 = m.optics.intensity
    print("intensity0", i0)
    m.optics.intensity = i0 + 0.15
    out = {"params": params, "truth": truth}
    a0 = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
    out["start"] = (np.asarray(a0.data, dtype=np.float32), a0.metadata.binary_result.pixel_size.x * 1e9)
    print("start", a0.data.mean(), a0.data.std(), out["start"][1])
    mg = min(mags, key=lambda v: abs(v.nominal - 7300))
    m.optics.magnification.value = mg
    t0 = time.time()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 4096, 1.0)
    print("time", time.time() - t0)
    a = np.asarray(img.data, dtype=np.float32)
    pix = img.metadata.binary_result.pixel_size.x * 1e9
    out["big"] = (a, pix)
    print("big", a.mean(), a.std(), np.percentile(a, [1, 50, 99]), pix)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    out["particles"] = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, eqd=float(p["equivalent_diameter_nm"]), asp=float(sk._aspect(p)),
                             shape=p["shape"], size=p["size_nm"]) for p in ps]
    mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    out["mtruth"] = {k: v for k, v in mt.items() if k != "objects"}
    print(out["mtruth"])
    k = 4
    small = a.reshape(1024, k, 1024, k).mean(axis=(1, 3))
    lo, hi = np.percentile(small, [0.5, 99.5])
    iio.imwrite(LAB + "e5_s%d_full.png" % seed, (np.clip((small - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    b = a[1500:2524, 1500:2524]
    lo, hi = np.percentile(b, [0.5, 99.5])
    iio.imwrite(LAB + "e5_s%d_crop.png" % seed, (np.clip((b - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    pickle.dump(out, open(LAB + "e5_s%d.pkl" % seed, "wb"))
