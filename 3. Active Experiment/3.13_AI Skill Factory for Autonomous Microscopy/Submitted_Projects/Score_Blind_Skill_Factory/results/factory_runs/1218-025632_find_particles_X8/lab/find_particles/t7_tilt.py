import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
tilts = [(0, 0), (0.003, 0), (0.006, 0), (0, 0.006), (-0.006, 0), (0.012, 0)]
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3600, cy - 3600, cx + 3600, cy + 3600)
    mats = sorted(set(p["material"] for p in ps))
    shapes = sorted(set(p["shape"] for p in ps))
    rows = []
    for p in ps:
        rows.append([p["x_nm"] - cx, p["y_nm"] - cy, mats.index(p["material"]), shapes.index(p["shape"]), p["equivalent_diameter_nm"],
                     p["euler_bunge_deg"][0] if p.get("euler_bunge_deg") is not None else 0,
                     p["euler_bunge_deg"][1] if p.get("euler_bunge_deg") is not None else 0,
                     p["euler_bunge_deg"][2] if p.get("euler_bunge_deg") is not None else 0])
    np.save(LAB + "t7_truthmat_%d.npy" % seed, np.array(rows))
    print("materials", mats, "shapes", shapes, "sample", ps[0]["population"], ps[0]["euler_bunge_deg"], ps[0]["beam_direction_uvw"])
    o = m.optics
    o.magnification.value = next(v for v in o.magnification.available_values if v.nominal == 8300)
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    frames = []
    for k, (tx, ty) in enumerate(tilts):
        t0 = time.time()
        o.deflectors.beam_tilt = (tx, ty)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 2.4)
        a = img.data.astype(np.float32)
        frames.append(a)
        print("tilt", (tx, ty), "mean %.0f" % a.mean(), "dt %.1f" % (time.time() - t0), flush=True)
    o.deflectors.beam_tilt = (0, 0)
    mech.retract()
    np.save(LAB + "t7_frames_%d.npy" % seed, np.array(frames))
