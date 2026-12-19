import importlib.util, math, sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("s3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
px = {193: 1.745, 403: 3.49}[seed]
a = np.load(LAB + "t3diag_%d.npy" % seed).astype(float)
T = np.load(LAB + "t4truth_%d.npy" % seed)
n = a.shape[0]
print("frame", a.shape, "mean", a.mean(), "std/mean", a.std() / a.mean())
dmin = {193: 20.0, 403: 40.0}[seed]
# in view, wanted
inv = (T[:, 0] > 5) & (T[:, 0] < n - 5) & (T[:, 1] > 5) & (T[:, 1] < n - 5)
W = T[inv & (T[:, 4] > 0)]
A = T[inv]
print("in view all", len(A), "wanted", len(W))
# smoothed contrast, several scales; sample at wanted positions and at random positions
sb = 20.0
bg = ndi.gaussian_filter(a, sb)
c = a / bg - 1.0
for sg in (1.0, 1.5, 2.3, 3.5):
    g = ndi.gaussian_filter(c, sg)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    sd = g.std()
    at = ndi.map_coordinates(g, [W[:, 0], W[:, 1]], order=1)
    # best within 1 px
    rng = np.random.default_rng(1)
    rr = ndi.map_coordinates(g, [rng.uniform(5, n - 5, 4000), rng.uniform(5, n - 5, 4000)], order=1)
    print("sg %.1f mad %.5f sd %.5f | wanted: median z %.2f, frac z<-2 %.2f, frac<-3 %.2f | random: frac z<-2 %.3f <-3 %.3f" % (
        sg, mad, sd, np.median(at / mad), np.mean(at / mad < -2), np.mean(at / mad < -3), np.mean(rr / mad < -2), np.mean(rr / mad < -3)))
    # by size bins
    for lo, hi in ((20, 30), (30, 45), (45, 60)):
        s = (W[:, 2] >= lo) & (W[:, 2] < hi)
        if s.sum():
            print("     d %d-%d: n %d median z %.2f frac<-3 %.2f" % (lo, hi, s.sum(), np.median(at[s] / mad), np.mean(at[s] / mad < -3)))
