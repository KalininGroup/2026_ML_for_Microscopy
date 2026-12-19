import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from scipy import ndimage as ndi

sk = bench()
seed = 313


def rms(a):
    c = a[a.shape[0] // 4:3 * a.shape[0] // 4, a.shape[1] // 4:3 * a.shape[1] // 4]
    g = c / ndi.gaussian_filter(c, 40) - 1
    return g.std()


def off(m):
    return np.round(sk.metrics(m)["fullsim"]["objOff_mrad"], 3).tolist()


with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    o.intensity = 0.577
    print("off before insert", off(m))
    mech.insert()
    print("off after insert", off(m), mech.insertion_state)
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    print("off after select", off(m))
    for i in range(3):
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float)
        print("frame", i, "rms %.4f mean %.0f" % (rms(a), a.mean()), "off", off(m))
    mech.retract()
    print("off after retract", off(m))
    mech.insert()
    mech.aperture = aps[0]
    print("off after re-insert", off(m))
    # change magnification right after insertion, then first frame
    vals = list(o.magnification.available_values)
    mag8 = min(vals, key=lambda v: abs(v.nominal - 8300))
    mag20 = o.magnification.value
    o.magnification.value = mag8
    for i in range(3):
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.3).data.astype(float)
        print("8300x frame", i, "rms %.4f mean %.0f" % (rms(a), a.mean()), "off", off(m))
    o.magnification.value = mag20
    a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float)
    print("20kx again", "rms %.4f mean %.0f" % (rms(a), a.mean()), "off", off(m))
    mech.retract()
