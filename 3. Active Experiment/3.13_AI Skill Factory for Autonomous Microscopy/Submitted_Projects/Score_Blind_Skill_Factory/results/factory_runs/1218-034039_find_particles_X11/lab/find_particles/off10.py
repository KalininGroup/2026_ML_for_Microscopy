import importlib.util, json, sys, math
import numpy as np
from scipy.spatial import cKDTree
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try2/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[1]); key = "n1024_t2.0"; f = float(sys.argv[2])
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
params = json.loads(str(z["params"])); mt = json.loads(str(z["mt_" + key]))
a = z[key].astype(float); H = a.shape[0]; px = 3006.49877956964 / H; c0 = (H - 1) / 2
th = math.radians(83.75)
Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([1, -1])
Rinv = np.linalg.inv(Rm)
cen = np.array(mt["centre_nm"]); parts = mt["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
tree = cKDTree(P)
sk._EDGE_FRAC[0] = f
dets, info = sk._detect(a, px, params["size_nm"][0], params["size_nm"][1])
print("n dets", len(dets), info["sigmas"])
n = 0
for dd in dets:
    if dd["cut"]:
        continue
    q = np.array([(dd["col"] - c0) * px, (dd["row"] - c0) * px]); X = cen + Rinv @ q
    dist, j = tree.query(X)
    p = parts[j]
    if dist < 10 and p["shape"] == "rod" and p["size_nm"]["L"] > 40:
        L = 0.866 * dd["major"]
        print("rod true L %.1f d %.1f (px: L %.1f d %.1f) | est major %.1f minor %.1f area %.0f sigma %.1f L_rect %.1f w %.1f | z %.1f" % (p["size_nm"]["L"], p["size_nm"]["d"], p["size_nm"]["L"] / px, p["size_nm"]["d"] / px, dd["major"], dd["minor"], dd["area"], dd["sigma"], L, dd["area"] / L, dd["z"]))
        n += 1
        if n > 14:
            break
