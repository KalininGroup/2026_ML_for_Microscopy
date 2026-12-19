import importlib.util
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
L = "<repo>/results/factory_runs/1218-022232_find_particles_A/"
spec = importlib.util.spec_from_file_location("s", L + "loop2/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
a = np.load(L + "lab/find_particles/img_242_0.6.npy")
T = np.load(L + "lab/find_particles/truth_242.npy")
A = np.array([[0.0958, 0.9954], [0.9954, -0.0958]])
keep2, _ = mod._detect(a, 2.936, [0, 1e4], [0, 1e4])
P2 = np.array([((x - 512) * 2.936, (y - 512) * 2.936) for x, y, dd, s in keep2]) @ A.T
d2, _ = cKDTree(P2).query(T[:, :2])
inv = (np.abs(T[:, 0]) < 1400) & (np.abs(T[:, 1]) < 1400)
bg = ndi.gaussian_filter(a, 25)
g = ndi.gaussian_filter(a, 1.5) - bg
mad = np.median(np.abs(g)) * 1.4826
Ai = np.linalg.inv(A)
rows = []
for t, dd in zip(T, d2):
    if not (abs(t[0]) < 1400 and abs(t[1]) < 1400):
        continue
    q = Ai @ t[:2] / 2.936 + 512
    x, y = int(round(q[0])), int(round(q[1]))
    z = g[y - 2:y + 3, x - 2:x + 3].min() / mad
    rows.append((t[2], t[3], dd < 20, z))
rows = np.array(rows)
for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 60), (60, 200)):
    s = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    print("d %d-%d: n=%d detected=%d  median z of missed %.1f of found %.1f" % (lo, hi, s.sum(), rows[s, 2].sum(),
          np.median(rows[s & (rows[:, 2] == 0), 3]) if (s & (rows[:, 2] == 0)).any() else 0,
          np.median(rows[s & (rows[:, 2] == 1), 3]) if (s & (rows[:, 2] == 1)).any() else 0))
