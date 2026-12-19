"""Experiment f1: one frame at start (no stitching), compare with true particles under 8 axis mappings."""
import json, sys, math
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    cfg = sk._cfg(m)
    o = m.optics
    # spread beam: raise intensity until flat
    inten = float(o.intensity)
    for _ in range(14):
        d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data.astype(float)
        k = 32
        corners = min(d[:k, :k].mean(), d[:k, -k:].mean(), d[-k:, :k].mean(), d[-k:, -k:].mean())
        if corners > 0.8 * np.percentile(ndi.uniform_filter(d, 9), 98):
            break
        inten += 0.03
        o.intensity = inten
    o.intensity = inten + 0.02
    foc = o.focusing.tem
    foc.defocus = foc.defocus - 4000e-9
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
    data = img.data.astype(float)
    px = float(img.metadata.binary_result.pixel_size.x) * 1e9
    mt = json.loads(cfg.get_value("twin.mtruth"))
    last = mt["last"]
    print("mtruth last keys", list(last.keys()))
    for k, v in last.items():
        s = json.dumps(v, default=float)
        print(" ", k, s[:300])
    print("px", px, "stage", m.specimen.stage.position)
    np.save(LAB + "f1_%d.npy" % seed, data)
    json.dump({"last": last, "truth": truth, "px": px, "params": params}, open(LAB + "f1_%d.json" % seed, "w"), default=float)
    print("metrics", sk.metrics(m))
