"""Loop2 try3 experiment 1: does focus change the contrast of small particles at the start magnification?
Takes 1024 px / 3 s frames at several defocus offsets (relative), records the true defocus and a sharpness metric."""
import pickle
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
offs = [-2000, -1000, -500, 0, 500, 1000, 2000]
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
        cur = 0.0
        for d in offs:
            f.defocus = float(d) * 1e-9
            met = sk.metrics(m)
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 3.0)
            a = np.asarray(img.data, dtype=float)
            bg = ndi.gaussian_filter(a, 40)
            fl = a / bg
            b1 = ndi.gaussian_filter(fl, 1.0) - ndi.gaussian_filter(fl, 6.0)
            b2 = ndi.gaussian_filter(fl, 2.0) - ndi.gaussian_filter(fl, 8.0)
            hp = fl - ndi.gaussian_filter(fl, 1.0)
            # noise: std of pixel-to-pixel difference
            nz = float(np.std(np.diff(fl, axis=1)) / np.sqrt(2))
            res.append(dict(off=d, true_defocus=met['defocus_nm'], med=float(np.median(a)), s1=float(b1.std()), s2=float(b2.std()), noise=nz,
                            img=a.astype(np.float32)))
            print('seed', seed, 'off', d, 'true_df %.0f' % met['defocus_nm'], 'med %.0f' % np.median(a), 'band1 std %.5f' % b1.std(),
                  'band2 std %.5f' % b2.std(), 'noise %.5f' % nz, flush=True)
        f.defocus = 0.0
        o.intensity = i0
        pickle.dump(res, open(LAB + 'f1_seed%d.pkl' % seed, 'wb'))
