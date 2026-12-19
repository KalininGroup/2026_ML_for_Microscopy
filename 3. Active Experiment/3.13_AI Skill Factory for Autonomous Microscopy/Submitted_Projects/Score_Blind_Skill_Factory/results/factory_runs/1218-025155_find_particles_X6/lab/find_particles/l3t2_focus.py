"""Loop3 try2 exp 1: focus sweep at 20 kx on two weak seeds. Truth-free dark-tail metrics of the band-passed image,
plus the true defocus (metrics) to see where true focus is."""
import pickle
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
offs = [-1600, -1000, -500, 0, 500, 1000, 1600]
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, 'find_particles', seed)
        print('seed', seed, params, flush=True)
        o = m.optics
        i0 = float(o.intensity)
        o.intensity = i0 + 0.10
        f = o.focusing.tem
        res = []
        for d in offs:
            f.defocus = float(d) * 1e-9
            met = sk.metrics(m)
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.0)
            a = np.asarray(img.data, dtype=float)
            bg = ndi.gaussian_filter(a, 30)
            fl = a / bg
            out = []
            for s1, s2 in ((1.5, 8.0), (3.0, 12.0)):
                b = ndi.gaussian_filter(fl, s1) - ndi.gaussian_filter(fl, s2)
                sd = 1.4826 * np.median(np.abs(b - np.median(b)))
                dark = b < -4 * sd
                lab, n = ndi.label(dark)
                sz = ndi.sum(dark, lab, range(1, n + 1)) if n else np.array([])
                out.append((sd, float(stats.skew(b.ravel())), float(np.percentile(b, 0.3) / sd), int((sz >= 6).sum())))
            res.append(dict(off=d, true_defocus=met['defocus_nm'], img=a.astype(np.float32)))
            print('seed', seed, 'off', d, 'true_df %.0f' % met['defocus_nm'], 'med %.0f' % np.median(a),
                  ' | s1.5: sd %.5f skew %.2f p0.3/sd %.2f nblob %d' % out[0],
                  ' | s3: sd %.5f skew %.2f p0.3/sd %.2f nblob %d' % out[1], flush=True)
        f.defocus = 0.0
        o.intensity = i0
        pickle.dump(res, open(LAB + 'l3t2_focus_seed%d.pkl' % seed, 'wb'))
