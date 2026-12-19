import importlib.util, math
import numpy as np
from scipy.spatial import cKDTree
L = "<repo>/results/factory_runs/1218-022232_find_particles_A/"
spec = importlib.util.spec_from_file_location("s", L + "loop2/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
a = np.load(L + "lab/find_particles/img_242_0.6.npy")
T = np.load(L + "lab/find_particles/truth_242.npy")
size, aspect = [20, 60], [1.0, 1.6]
sel = (T[:, 2] >= size[0]) & (T[:, 2] <= size[1]) & (T[:, 3] >= aspect[0]) & (T[:, 3] <= aspect[1])
Tf = T[sel]
print("true filtered", len(Tf), "of", len(T))
keep, nall = mod._detect(a, 2.936, size, aspect)
print("detected", len(keep), nall)
A = np.array([[0.0958, 0.9954], [0.9954, -0.0958]])
P = np.array([((x - 512) * 2.936, (y - 512) * 2.936) for x, y, d, s in keep])
X = P @ A.T
tr = cKDTree(Tf[:, :2])
d, i = tr.query(X)
print("matched<20", int((d < 20).sum()), "of", len(X))
# which true particles are detected (any size filter): visible?
keep2, _ = mod._detect(a, 2.936, [0, 1e4], [0, 1e4])
P2 = np.array([((x - 512) * 2.936, (y - 512) * 2.936, dd, s) for x, y, dd, s in keep2])
X2 = P2[:, :2] @ A.T
d2, i2 = cKDTree(T[:, :2]).query(X2)
print("all blobs", len(X2), "within 20 nm of any true", int((d2 < 20).sum()))
for k in range(len(X2)):
    if d2[k] < 20:
        print("blob d=%.0f asp=%.1f  true d=%.0f asp=%.1f" % (P2[k, 2], P2[k, 3], T[i2[k], 2], T[i2[k], 3]))
inview = Tf[(np.abs(Tf[:, 0]) < 1400) & (np.abs(Tf[:, 1]) < 1400)]
print("true filtered in view", len(inview))
