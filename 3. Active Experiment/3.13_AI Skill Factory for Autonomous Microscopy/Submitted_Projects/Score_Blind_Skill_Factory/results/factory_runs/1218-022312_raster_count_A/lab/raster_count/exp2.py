import sys, json
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

sk = bench()
with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in (140, 182, 215, 300):
        params, truth = sk.prepare(m, "raster_count", seed)
        x0, y0, x1, y1 = params["region_nm"]
        ntrue = sk.check(m, "raster_count", params, truth, {"count": 0})[1]["true"]
        opt = m.optics
        i0 = opt.intensity
        fo = opt.focusing.tem
        f0 = fo.defocus
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
        p = m.specimen.stage.position
        sx, sy = p.x * 1e9, p.y * 1e9
        opt.intensity = i0 + 0.12
        out = []
        for df in (-2, -3, -4, -5, -6):
            fo.defocus = f0 + df * 1e-6
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.0)
            d = np.array(img.data, float)
            px = float(img.metadata.binary_result.pixel_size.x) * 1e9
            b = ndi.gaussian_filter(d, 1.0) - ndi.gaussian_filter(d, 6.0)
            mad = 1.4826 * np.median(np.abs(b - np.median(b)))
            z = -b / mad
            res = {}
            for k in (7, 8, 10):
                lab, n = ndi.label(z > k)
                cs = ndi.center_of_mass(z > k, lab, np.arange(1, n + 1)) if n else []
                c = 0
                for r, cc in cs:
                    X = sx + (cc - 512) * px
                    Y = sy + (r - 512) * px
                    if x0 <= X <= x1 and y0 <= Y <= y1:
                        c += 1
                res[k] = c
            tdf = json.loads(m.service.autoscript.server.configuration.get_value("twin.metrics"))["defocus_nm"]
            out.append((df, round(tdf), res))
        print(seed, "true", ntrue, out, flush=True)
        fo.defocus = f0
        opt.intensity = i0
