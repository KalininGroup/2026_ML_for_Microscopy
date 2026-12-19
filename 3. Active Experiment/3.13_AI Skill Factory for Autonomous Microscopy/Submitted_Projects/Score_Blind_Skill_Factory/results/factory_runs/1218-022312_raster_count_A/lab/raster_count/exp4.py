import json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
sk = bench()
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 453)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    opt = m.optics
    mags = list(opt.magnification.available_values)
    print([v.nominal for v in mags][:40], opt.magnification.value.nominal)
    d0 = sk.metrics(m)["defocus_nm"]
    opt.focusing.tem.defocus = -d0 * 1e-9
    fig, ax = plt.subplots(2, 3, figsize=(24, 16))
    for k, nom in enumerate((20000, 30000, 50000)):
        v = min(mags, key=lambda a: abs(a.nominal - nom))
        opt.magnification.value = v
        opt.intensity = 0.457138 + 0.1
        for ii in (0.0, 0.1, 0.2, 0.3):
            opt.intensity = 0.457138 + ii
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.1)
            print(nom, ii, np.mean(im.data), np.mean(im.data[:10, :10]))
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0).data, float)
        g = ndi.gaussian_filter(d, 1.5) - ndi.gaussian_filter(d, 10)
        print(v.nominal, d.mean(), g.std())
        ax[0, k].imshow(d, cmap="gray"); ax[1, k].imshow(g, cmap="gray", vmin=-3 * g.std(), vmax=3 * g.std())
        try:
            print(json.loads(sk.cfg.get_value("twin.mtruth"))["last"])
        except Exception as e:
            print("mtruth", repr(e))
    plt.savefig(OUT + "exp4.png", dpi=40)
