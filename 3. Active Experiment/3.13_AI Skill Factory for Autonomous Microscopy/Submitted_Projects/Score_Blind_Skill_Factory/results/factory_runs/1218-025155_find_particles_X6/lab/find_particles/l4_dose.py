"""Loop3 try3 exp 1: contrast-to-noise of the WANTED particles in a 20 kx frame (high dose per nm2) vs the big frame.
Truth-based, development only. Seed 291 (round/large)."""
import sys, math, pickle, collections
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from mlm3 import skills
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    print(params, truth, flush=True)
    o = m.optics
    i0 = float(o.intensity)
    o.intensity = i0 + 0.10
    out = {}
    for n, t in ((1024, 2.0), (2048, 4.0)):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
        a = np.asarray(img.data, dtype=float)
        px = float(img.metadata.binary_result.pixel_size.x) * 1e9
        out[n] = (a.astype(np.float32), px, t)
        print(n, t, px, np.median(a), flush=True)
    o.intensity = i0
    ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
    ps = skills._particles('MgO_Au_ZnO_powder', cx + ox - 2500, cy + oy - 2500, cx + ox + 2500, cy + oy + 2500)
    pickle.dump(dict(out=out, params=params, truth=truth, ps=ps), open(LAB + 'l4_dose_%d.pkl' % seed, 'wb'))
print('done')
