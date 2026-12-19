import json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from scipy import ndimage as ndi
sk = bench()
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 453)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    opt = m.optics
    opt.intensity = 0.457138 + 0.1
    d0 = sk.metrics(m)["defocus_nm"]
    ntrue = sk.check(m, "raster_count", params, truth, {"count": 0})[1]["true"]
    print("ntrue", ntrue)
    for off in (0, -400, 400, -800, 800):
        opt.focusing.tem.defocus = (-d0 + off) * 1e-9
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.0).data, float)
        c = d[100:-100, 100:-100]
        for sg in (1.0, 2.0):
            s = ndi.gaussian_filter(c, sg) - ndi.gaussian_filter(c, 10)
            mad = 1.4826 * np.median(np.abs(s - np.median(s)))
            res = []
            for t in (3, 4, 5, 6):
                lab, n = ndi.label(-s > t * mad)
                res.append(n)
            print("off", off, "sg", sg, "mad/mean", mad / c.mean(), "min/mad", -s.min() / mad, "counts@3..6", res, "(crop area frac %.2f)" % (0.8 * 0.8))
