import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import registration

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
t = np.load(LAB + 'seed12_tiles.npz')['tiles']
print(t.shape, [(round(float(x.mean()), 1), round(float(x.std()), 1)) for x in t])


def sv(a, name):
    lo, hi = np.percentile(a, [0.5, 99.5])
    Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(LAB + name)


sv(t[0], 's12_ref.png')
sv(t[1], 's12_cal1.png')
sv(t[2], 's12_cal2.png')
for i in (1, 2):
    s = registration.phase_cross_correlation(t[0], t[i], upsample_factor=10)[0]
    print(i, 'raw', s)
    s = registration.phase_cross_correlation(ndi.gaussian_filter(t[0], 1.5), ndi.gaussian_filter(t[i], 1.5), upsample_factor=10)[0]
    print(i, 'smooth', s)
print('diff ref-cal1 std', (t[0] - t[1]).std(), ' ref std', t[0].std())
