"""Loop2 try2 experiment 1: image quality of the start-magnification tiles (1024 / 2048 / 4096 px) of one seed.
Saves frames + truth in the skill frame (development only)."""
import pickle
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    ox, oy = truth['offset_nm']
    cx, cy = truth['centre_nm']
    from mlm3 import skills as S
    ps = S._particles('MgO_Au_ZnO_powder', cx + ox - 4500, cy + oy - 4500, cx + ox + 4500, cy + oy + 4500)
    tl = []
    for p in ps:
        s = p['size_nm']
        tl.append(dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, deq=float(p['equivalent_diameter_nm']), pop=p['population'],
                       a=s.get('a'), d=s.get('d'), L=s.get('L')))
    m.optics.intensity = 0.607
    imgs = []
    for n, t in ((1024, 3.0), (2048, 3.0), (2048, 1.0), (4096, 3.0)):
        t0 = time.time()
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
        a = np.asarray(im.data, dtype=np.float32)
        px = float(im.metadata.binary_result.pixel_size.x) * 1e9
        imgs.append(dict(n=n, t=t, px=px, img=a, wall=time.time() - t0))
        print(n, t, 'px %.3f' % px, 'median %.0f' % np.median(a), 'p1 %.0f p99 %.0f max %.0f' % (np.percentile(a, 1), np.percentile(a, 99), a.max()),
              'wall %.1f' % (time.time() - t0), flush=True)
    pickle.dump(dict(seed=seed, params=params, truth=tl, centre=(cx, cy), offset=(ox, oy), imgs=imgs),
                open(LAB + 't2_e1_seed%d.pkl' % seed, 'wb'))
    print(params)
