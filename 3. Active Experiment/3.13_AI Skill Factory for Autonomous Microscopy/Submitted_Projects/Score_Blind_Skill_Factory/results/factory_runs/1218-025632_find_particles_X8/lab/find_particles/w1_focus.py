import sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1])
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    o = m.optics
    f = o.focusing.tem
    d0 = f.defocus
    df_true0 = sk.metrics(m)["defocus_nm"]
    print("true defocus at start", df_true0, "readback", d0)
    o.magnification.value = next(v for v in o.magnification.available_values if v.nominal == 8300)
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    frames = []
    # targets: start, true focus (0), scherzer -60
    for tag, target in (("start", df_true0), ("zero", 0.0), ("m60", -60.7), ("m300", -300.0)):
        f.defocus = d0 + (target - df_true0) * 1e-9
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 3.0)
        a = img.data.astype(np.float32)
        frames.append(a)
        print(tag, "true defocus", sk.metrics(m)["defocus_nm"], "mean %.0f" % a.mean(), "dt %.1f" % (time.time() - t0), flush=True)
    f.defocus = d0
    mech.retract()
    np.save(LAB + "w1_frames_%d.npy" % seed, np.array(frames))
    print("restored true defocus", sk.metrics(m)["defocus_nm"])

# quick statistics
fr = np.load(LAB + "w1_frames_%d.npy" % seed)
for tag, a in zip(("start", "zero", "m60", "m300"), fr):
    bg = ndi.gaussian_filter(a, 40)
    r = a / bg - 1
    for s in (1.5, 3.0):
        g = ndi.gaussian_filter(r, s)
        mad = 1.4826 * np.median(np.abs(g - np.median(g)))
        lo = np.percentile(g, 0.5) - np.median(g)
        hi = np.percentile(g, 99.5) - np.median(g)
        print(tag, "sigma", s, "mad %.5f" % mad, "p0.5/mad %.2f" % (lo / mad), "p99.5/mad %.2f" % (hi / mad))
