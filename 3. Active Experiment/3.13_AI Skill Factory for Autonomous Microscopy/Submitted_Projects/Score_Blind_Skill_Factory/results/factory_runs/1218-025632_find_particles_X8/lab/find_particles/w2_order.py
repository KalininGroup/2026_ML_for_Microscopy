import sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
mode = sys.argv[2]   # "repeat" or "tiny_then_big"


def stat(tag, a):
    bg = ndi.gaussian_filter(a, 40)
    r = a / bg - 1
    g = ndi.gaussian_filter(r, 1.5)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    print(tag, "shape", a.shape, "mean %.0f" % a.mean(), "mad(s1.5) %.5f" % mad, flush=True)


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
    frames = []
    if mode == "repeat":
        for k in range(3):
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 3.0)
            a = img.data.astype(np.float32)
            frames.append(a)
            stat("repeat%d" % k, a)
    else:
        for k in range(8):
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
            stat("tiny%d" % k, img.data.astype(np.float32))
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 3.0)
        a = img.data.astype(np.float32)
        frames.append(a)
        stat("big_after_tiny", a)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 3.0)
        a = img.data.astype(np.float32)
        frames.append(a)
        stat("big2", a)
    mech.retract()
    np.save(LAB + "w2_%s_%d.npy" % (mode, seed), np.array(frames))
