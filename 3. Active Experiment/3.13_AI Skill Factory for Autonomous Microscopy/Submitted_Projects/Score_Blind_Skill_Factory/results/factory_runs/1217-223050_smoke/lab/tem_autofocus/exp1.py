import time, json, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage.registration import phase_cross_correlation
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "tem_autofocus", 7)
    mt = sk.metrics(m)
    print("metrics defocus", mt["defocus_nm"], "stig", mt["objStig_nm"], "scherzer", mt["scherzer_nm"])
    f = m.optics.focusing.tem
    d = m.optics.deflectors
    print("start defocus", f.defocus, "beam_tilt", d.beam_tilt, "avail", d.get_available_deflectors())
    t0 = time.time()
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    print("acq time", time.time() - t0, im.data.shape, im.metadata.binary_result.pixel_size.x)
    ref = im.data.astype(float)
    np.save(OUT + "im0.npy", ref)
    for tx in (0.0, 0.02, 0.05):
        d.beam_tilt = (tx, 0.0)
        t0 = time.time()
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
        sh, err, _ = phase_cross_correlation(ref, a, upsample_factor=20)
        print("tilt", tx, "shift (px)", sh, "t", round(time.time() - t0, 2), "metr df", sk.metrics(m)["defocus_nm"])
    d.beam_tilt = (0.0, 0.0)
