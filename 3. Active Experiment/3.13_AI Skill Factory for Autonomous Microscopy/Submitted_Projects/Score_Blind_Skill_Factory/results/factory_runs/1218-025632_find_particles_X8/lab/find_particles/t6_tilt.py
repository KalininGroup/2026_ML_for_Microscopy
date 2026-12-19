import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
tilts = [(0, 0), (0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05), (0.15, 0), (0, 0.15), (0.4, 0)]
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    o.magnification.value = next(v for v in o.magnification.available_values if v.nominal == 8300)
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    print("aperture", aps[0].diameter, "tilt0", o.deflectors.beam_tilt, "metrics", {k: v for k, v in sk.metrics(m).items() if "bj" in k.lower() or "ap" in k.lower() or "tilt" in k.lower()})
    frames = []
    for k, (tx, ty) in enumerate(tilts):
        t0 = time.time()
        o.deflectors.beam_tilt = (tx, ty)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 2.4)
        a = img.data.astype(np.float32)
        frames.append(a)
        print("tilt", (tx, ty), "readback", o.deflectors.beam_tilt, "mean %.0f" % a.mean(), "px", float(img.metadata.binary_result.pixel_size.x) * 1e9,
              "dt %.1f" % (time.time() - t0))
    o.deflectors.beam_tilt = (0, 0)
    mech.retract()
    np.save(LAB + "t6_frames_%d.npy" % seed, np.array(frames))
    ox, oy = truth["offset_nm"]
    print("metrics after", {k: v for k, v in sk.metrics(m).items() if "tilt" in k.lower() or "ap" in k.lower()})
