import numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from skimage.registration import phase_cross_correlation
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in (225, 179):
        sk.prepare(m, "tem_autofocus", seed)
        d = m.optics.deflectors
        f = m.optics.focusing.tem
        print("seed", seed, "start tilt", d.beam_tilt)
        def img():
            return m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
        for dz in (0, 500e-9, 1000e-9):
            f.defocus = dz
            t0 = sk.metrics(m)["defocus_nm"]
            res = []
            for t in (3e-3,):
                d.beam_tilt = Point(t, 0); a = img()
                d.beam_tilt = Point(-t, 0); b = img()
                d.beam_tilt = Point(0, t); c = img()
                d.beam_tilt = Point(0, -t); e = img()
                d.beam_tilt = Point(0, 0)
                px = a.metadata.binary_result.pixel_size.x * 1e9
                sx = phase_cross_correlation(a.data.astype(float), b.data.astype(float), upsample_factor=10)[0]
                sy = phase_cross_correlation(c.data.astype(float), e.data.astype(float), upsample_factor=10)[0]
                print("dz", dz, "true", t0, "px nm", px, "shift(px) x-tilt", sx, "y-tilt", sy)
