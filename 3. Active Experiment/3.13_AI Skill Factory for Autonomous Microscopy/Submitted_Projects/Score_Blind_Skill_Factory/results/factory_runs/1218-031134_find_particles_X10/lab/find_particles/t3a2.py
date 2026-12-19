import numpy as np
from scipy import ndimage as ndi
import imageio.v3 as iio
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
ref = np.load(LAB + "t3e1_ref.npy").astype(float)
b = np.load(LAB + "t3e1_1000_0.npy").astype(float)
def show(a, s):
    g = ndi.gaussian_filter(a, s)
    bg = ndi.gaussian_filter(a, 40)
    c = g / bg - 1
    lo, hi = np.percentile(c, [0.5, 99.5])
    return (np.clip((c - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
im = np.concatenate([show(ref, 1.2), show(b, 1.2)], axis=1)
iio.imwrite(LAB + "t3a2_pair.png", im)
for a in (ref, b):
    print(a.mean(), a.std() / a.mean(), np.percentile(a, [1, 50, 99]))
# noise: is it fixed pattern? correlation of the two raw images
x = ref - ndi.gaussian_filter(ref, 20)
y = b - ndi.gaussian_filter(b, 20)
print("zero-shift corr", (x * y).mean() / (x.std() * y.std()))
