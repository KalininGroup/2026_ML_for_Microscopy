import math, time, json
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage.registration import phase_cross_correlation

sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"


def grab(m, n=512, t=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x


with twin(slot=13) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "eucentric_height", 7)
    print("truth", truth, "metrics eucZ", sk.metrics(m)["eucentricZ_um"], "defocus", sk.metrics(m)["defocus_nm"])
    mags = list(m.optics.magnification.available_values)
    print("mags", [v.nominal for v in mags])
    print("stage", m.specimen.stage.position)
    print("mag now", m.optics.magnification.value)
    t0 = time.time()
    im0, px = grab(m)
    print("grab time", time.time() - t0, "pixel", px, "FOV um", px * 512 * 1e6)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(OUT + "e1_0.png", im0, cmap="gray")
    # tilt test
    for a in (-10, 10):
        m.specimen.stage.absolute_move(StagePosition(a=math.radians(a)))
        p = m.specimen.stage.position
        im, px = grab(m)
        sh, err, _ = phase_cross_correlation(im0, im, upsample_factor=10)
        print("alpha", a, "pos", p, "shift px (y,x)", sh, "um", sh * px * 1e6, "metric eucZ", sk.metrics(m)["eucentricZ_um"])
        plt.imsave(OUT + "e1_a%d.png" % a, im, cmap="gray")
    m.specimen.stage.absolute_move(StagePosition(a=0.0))
    # Z move test
    for dz in (5e-6, -5e-6):
        p = m.specimen.stage.position
        print("before z", p.z, "metric", sk.metrics(m)["eucentricZ_um"], "defocus", sk.metrics(m)["defocus_nm"])
        m.specimen.stage.absolute_move(StagePosition(z=p.z + dz))
        p = m.specimen.stage.position
        print("after z", p.z, "metric", sk.metrics(m)["eucentricZ_um"], "defocus", sk.metrics(m)["defocus_nm"])
