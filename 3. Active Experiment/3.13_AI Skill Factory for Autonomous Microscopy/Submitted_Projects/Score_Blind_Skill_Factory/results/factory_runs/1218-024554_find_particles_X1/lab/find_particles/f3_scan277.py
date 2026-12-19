"""f3: why did the focus scan fail on seed 277? print contrast values at the start tile for several exposures/sizes."""
import sys, importlib.util
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

spec = importlib.util.spec_from_file_location("s1", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try1/skill.py")
s1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s1)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    o.intensity = 0.5771
    print("true start defocus", sk.metrics(m)["defocus_nm"])
    for (n, t) in ((512, 0.3), (1024, 1.0)):
        cs = []
        for df in (-2.0, -1.0, 0.0, 1.0, 2.0):
            o.focusing.tem.defocus = df * 1e-6
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
            d = np.asarray(im.data, float)
            cs.append((s1._contrast(d), d.mean(), d.std()))
        cs = np.array(cs)
        offs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        a, b, c = np.polyfit(offs, cs[:, 0] ** 2, 2)
        print(n, t, "contrast", np.round(cs[:, 0], 5), "raw std", np.round(cs[:, 2], 1), "fit a %.3g vertex %.2f" % (a, -b / (2 * a)),
              "range ratio", (cs[:, 0] ** 2).max() / (cs[:, 0] ** 2).min())
