import json, time, sys, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io, exposure

LAB = "results/factory_runs/1218-005143_find_particles/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, "truth", truth)
    mt = sk.metrics(m)
    print("defocus_nm", mt["defocus_nm"], "euc", mt["eucentricZ_um"])
    mags = list(m.optics.magnification.available_values)
    print("cur mag", m.optics.magnification.value, [v.nominal for v in mags])
    cfg = sk._cfg(m)
    print("stage", m.specimen.stage.position)
    for npx, t in [(1024, 0.5), (2048, 0.5)]:
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, npx, t)
        dt = time.time() - t0
        d = img.data.astype(float)
        ps = img.metadata.binary_result.pixel_size.x
        print(npx, "shape", d.shape, "pixel_size", ps, "time", dt, "mean", d.mean(), "std", d.std())
        print("mtruth last", {k: v for k, v in json.loads(cfg.get_value("twin.mtruth"))["last"].items() if k != "objects"})
        lo, hi = np.percentile(d, [0.5, 99.5])
        io.imsave(LAB + "exp1_%d.png" % npx, (np.clip((d - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), check_contrast=False)
    # truth particles
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    ps_ = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    print("n all particles", len(ps_))
    print(ps_[:3])
    sel = [p for p in ps_ if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    print("n sel", len(sel))
    ds = np.array([p["equivalent_diameter_nm"] for p in ps_])
    print("diam percentiles", np.percentile(ds, [0, 10, 50, 90, 100]))
