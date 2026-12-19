"""Loop3 try3 exp 3: is the noise of two frames with the same settings independent (co-adding helps) or repeated?"""
import sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    o = m.optics
    i0 = float(o.intensity)
    o.intensity = i0 + 0.10
    fr = []
    for t in (1.0, 1.0, 1.0, 1.05):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, t)
        fr.append(np.asarray(img.data, dtype=float))
    o.intensity = i0
c = lambda a: a[300:700, 300:700]
for i, j in ((0, 1), (1, 2), (0, 2), (0, 3)):
    a, b = c(fr[i]), c(fr[j])
    sc = np.median(a) / np.median(b)
    d = a - b * sc
    print('pair', i, j, 'std(a-b)/sqrt(2)/mean = %.5f' % (d.std() / np.sqrt(2) / a.mean()),
          'poisson-like 1/sqrt(mean) = %.5f' % (1 / np.sqrt(a.mean())),
          'corr of residuals %.3f' % np.corrcoef((a - ndi.gaussian_filter(a, 4)).ravel(), (b - ndi.gaussian_filter(b, 4)).ravel())[0, 1])
print('done')
