import sys, time, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "tem_autofocus", 3)
    d = m.optics.deflectors; f = m.optics.focusing.tem
    def T(fn, n=6):
        ts = []
        for _ in range(n):
            t = time.time(); r = fn(); ts.append(time.time() - t)
        return np.round(np.median(ts), 3), r
    for exp in (0.2, 0.1, 0.05, 0.02, 0.01):
        t, im = T(lambda: m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp))
        print("acquire exp %.2f: median %.3f s   mean counts %.0f" % (exp, t, im.data.mean()))
    t, _ = T(lambda: setattr(d, "beam_tilt", (0.01, 0.0))); print("set beam_tilt", t)
    t, _ = T(lambda: d.beam_tilt); print("get beam_tilt", t)
    t, _ = T(lambda: setattr(f, "defocus", f.defocus)); print("set defocus", t)
    a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
    b = np.roll(a, 7, axis=0)
    t, _ = T(lambda: phase_cross_correlation(a, b, upsample_factor=20)); print("phase corr (up 20)", t)
    t, _ = T(lambda: phase_cross_correlation(a, b, upsample_factor=10)); print("phase corr (up 10)", t)
    t, _ = T(lambda: m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)); print("acquire+astype", t)
    # defocus noise vs exposure: repeat pair at fixed state and look at spread of shift
    d.beam_tilt = (0, 0)
    for exp in (0.2, 0.1, 0.05, 0.02):
        res = []
        for _ in range(6):
            d.beam_tilt = (-0.01, 0.0); a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp).data.astype(float)
            d.beam_tilt = (0.01, 0.0); b = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp).data.astype(float)
            res.append(phase_cross_correlation(a, b, upsample_factor=20)[0])
        res = np.array(res)
        print("exp %.2f: shift mean %s std %s px" % (exp, np.round(res.mean(0), 3), np.round(res.std(0), 3)))
    d.beam_tilt = (0, 0)
