import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage import io as skio, exposure

OUT = "results/factory_runs/1217-231516_particles/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
with twin(slot=17) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, truth)
    mags = [v.nominal for v in m.optics.magnification.available_values]
    print("mags", mags)
    print("cur mag", m.optics.magnification.value.nominal)
    p = m.specimen.stage.position
    print("stage", p.x * 1e9, p.y * 1e9)
    cfg = sk._cfg(m)
    t0 = time.time()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
    print("t", time.time() - t0, img.data.shape, img.data.dtype, img.data.mean(), img.data.std())
    print("pix", img.metadata.binary_result.pixel_size.x, img.metadata.binary_result.pixel_size.y)
    print("mtruth", cfg.get_value("twin.mtruth")[:1500])
    print("metrics", {k: v for k, v in sk.metrics(m).items() if k in ("defocus_nm", "scherzer_nm")})
    d = img.data.astype(float)
    lo, hi = np.percentile(d, [1, 99])
    skio.imsave(OUT + f"s{seed}_20k.png", (np.clip((d - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print("n particles in 6um box", len(ps))
    print(ps[0])
    sel = [q for q in ps if params["size_nm"][0] <= q["equivalent_diameter_nm"] <= params["size_nm"][1]
           and params["aspect"][0] <= sk._aspect(q) <= params["aspect"][1]]
    print("n sel", len(sel))
    for q in sel[:15]:
        print(round(q["x_nm"] - cx, 1), round(q["y_nm"] - cy, 1), round(q["equivalent_diameter_nm"], 1), round(sk._aspect(q), 2), q.get("material"))
    # all particles within the central +-FOV/2
    json.dump({"ps": [{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in q.items()} for q in ps]},
              open(OUT + f"s{seed}_truth.json", "w"), default=str)
