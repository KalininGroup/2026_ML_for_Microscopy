"""Through-focus series at the start view (flat spread beam, C2 +0.12), 1024 px, 3 s; records true defocus (metrics)."""
import pickle, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
offs = [float(v) for v in sys.argv[2:]]
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, flush=True)
    m.optics.intensity = m.optics.intensity + 0.12
    f = m.optics.focusing.tem
    d0 = sk.metrics(m)["defocus_nm"]
    rec = []
    for dz in offs:
        f.defocus = dz * 1e-9
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
        a = np.asarray(img.data, dtype=np.float32)
        d = sk.metrics(m)["defocus_nm"]
        rec.append({"dz": dz, "true_defocus": d, "data": a, "pix": float(img.metadata.binary_result.pixel_size.x) * 1e9})
        print("dz", dz, "true defocus", round(d, 1), "%.1fs" % (time.time() - t0), flush=True)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    parts = [{"x": p["x_nm"] - ox, "y": p["y_nm"] - oy, "eqd": p["equivalent_diameter_nm"], "asp": sk._aspect(p), "size": dict(p["size_nm"])} for p in ps]
    pickle.dump({"seed": seed, "params": params, "truth": truth, "d0": d0, "rec": rec, "particles": parts, "start": truth["centre_nm"]},
                open(LAB + "y3_focus_%d.pkl" % seed, "wb"))
