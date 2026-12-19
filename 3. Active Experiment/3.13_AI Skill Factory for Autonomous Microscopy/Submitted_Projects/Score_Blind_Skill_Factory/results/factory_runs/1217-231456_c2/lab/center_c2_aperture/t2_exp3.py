"""try2 実験3: (a) 撮影時間の画素数・露光依存、(b) 新しい版を多くの seed で順に（工場と同じ順序で）、512 px と 256 px の両方で走らせる。"""
import sys, importlib.util, time
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from factory.twin import twin, bench

path = sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]]
spec = importlib.util.spec_from_file_location("sk_under_test", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()

with twin(slot=15) as port:
    m = sk.connect(port)
    C2 = m.optics.aperture_mechanisms.C2
    # (a) 撮影時間
    sk.prepare(m, "center_c2_aperture", seeds[0])
    mags = list(m.optics.magnification.available_values)
    mag0 = m.optics.magnification.value
    m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
    I0 = m.optics.intensity
    for size in (512, 256, 128):
        for exp in (0.1, 0.03):
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
                ts.append(time.perf_counter() - t)
            print("bench size=%d exp=%.2f shape=%s px=%.3g  t/img=%.3f s" % (size, exp, im.data.shape, im.metadata.binary_result.pixel_size.x, np.mean(ts)))
    t = time.perf_counter()
    for i in range(6):
        m.optics.intensity = I0 + 0.01 * i
    print("bench set intensity x6: %.3f s" % (time.perf_counter() - t))
    p = C2.position
    t = time.perf_counter()
    for i in range(6):
        C2.position = Point(p.x + 1e-7 * i, p.y)
    print("bench set C2 position x6: %.3f s" % (time.perf_counter() - t))
    C2.position = p
    m.optics.magnification.value = mag0
    m.optics.intensity = I0
    # (b) スキル
    tot = {512: [0, 0, 0.0, 0], 256: [0, 0, 0.0, 0]}
    for seed in seeds:
        sk.prepare(m, "center_c2_aperture", seed)
        p_start = C2.position
        before = sk.metrics(m)["c2Aperture"]
        for size in (512, 256):
            C2.position = p_start
            t = time.perf_counter()
            res = mod.run(m, size=size)
            dt = time.perf_counter() - t
            after = sk.metrics(m)["c2Aperture"]
            ok = after < 0.01
            tot[size][0] += ok; tot[size][1] += 1; tot[size][2] += dt; tot[size][3] += res.get("n_images", 0)
            print("seed %3d size %d before=%.4f after=%.4f %s %.1fs n=%s pair=%s r=%s %s margin=%s %s" % (
                seed, size, before, after, "PASS" if ok else "FAIL", dt, res.get("n_images"), res.get("pair"),
                [res.get("resid_um_%d" % i) for i in range(4) if res.get("resid_um_%d" % i) is not None], "unv" if res.get("unverified_last_step") else "",
                res.get("margin_min_px512"), res.get("error", "")))
    for size, (p_, n_, s_, im_) in tot.items():
        print("TOTAL size %d: %d/%d pass, mean %.1fs, mean images %.1f" % (size, p_, n_, s_ / max(n_, 1), im_ / max(n_, 1)))
