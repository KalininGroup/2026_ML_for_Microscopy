"""Loop3 try3 exp 2: does the camera clip act per native pixel (then binning gives no more dose) or per binned pixel?
Low magnification, spread beam (0.707): counts and clipping vs frame size and exposure."""
import sys, pickle
import numpy as np
sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    o = m.optics
    i0 = float(o.intensity)
    mag = o.magnification
    cur = mag.value
    best = None
    for v in mag.available_values:
        try:
            if v.magnification_sub_mode != cur.magnification_sub_mode or v.objective_lens_mode != cur.objective_lens_mode:
                continue
            fov = 3006.0 * float(cur.calibrated) / float(v.calibrated)
        except Exception:
            continue
        if fov >= 6600 and (best is None or fov < best[0]):
            best = (fov, v)
    print('low mag', best[0], flush=True)
    mag.value = best[1]
    o.intensity = i0 + 0.25
    res = {}
    for n, t in ((2048, 5.0), (2048, 10.0), (1024, 10.0), (4096, 5.0), (4096, 10.0)):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
        a = np.asarray(img.data, dtype=float)
        px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        c = a[n // 2 - n // 8:n // 2 + n // 8, n // 2 - n // 8:n // 2 + n // 8]
        print(n, t, 'px %.3f' % px, 'median %.0f' % np.median(c), 'max %.0f' % c.max(), 'p99.9 %.0f' % np.percentile(c, 99.9),
              'per native px/s %.0f' % (np.median(c) / t / (4096 // n) ** 2), 'frac at max %.4f' % (c >= c.max() - 0.5).mean(), flush=True)
    mag.value = cur
    o.intensity = i0
print('done')
