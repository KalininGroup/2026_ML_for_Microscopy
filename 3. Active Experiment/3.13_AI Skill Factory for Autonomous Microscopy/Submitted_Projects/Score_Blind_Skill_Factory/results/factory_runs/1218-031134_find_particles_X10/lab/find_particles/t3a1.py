import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
ref = np.load(LAB + "t3e1_ref.npy").astype(float)
print(ref.shape, ref.mean(), ref.std() / ref.mean())
def prep(a):
    bg = ndi.gaussian_filter(a, 30)
    c = a / bg - 1
    return ndi.gaussian_filter(c, 1.5)
# true centre shifts (nm) from the experiment (specimen frame) for moves 1..5, pixel 2.936 nm
true = {(1000, 0): (816.6, -0.0098), (0, 1000): (27.99, 731.3), (-1000, 0): (-688.8, -25.4), (0, -1000): (187.1, -579.1), (1500, 1500): (1358.2, 1283.4)}
prev = (0.0, 0.0)
prevname = "ref"
previmg = ref
for k, (tx, ty) in true.items():
    a = np.load(LAB + "t3e1_%d_%d.npy" % k).astype(float)
    # register against previous frame and against ref
    for nm, r in (("prev", previmg), ("ref", ref)):
        try:
            d, err, _ = phase_cross_correlation(prep(r), prep(a), upsample_factor=10)
        except Exception as e:
            print(e); continue
        # d = (dy, dx) shift to apply to a to align with r
        print(k, nm, "shift(row,col) px", d.round(1), "err", round(float(err), 3))
    previmg = a
