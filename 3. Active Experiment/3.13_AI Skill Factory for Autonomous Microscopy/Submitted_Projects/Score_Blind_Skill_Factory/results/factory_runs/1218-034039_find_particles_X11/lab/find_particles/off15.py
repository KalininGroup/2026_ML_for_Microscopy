import importlib.util, json, sys, math
import numpy as np
from scipy.spatial import cKDTree
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try2/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[1]); key = "n1024_t2.0"
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
params = json.loads(str(z["params"])); mt = json.loads(str(z["mt_" + key]))
truth = json.loads(str(z["truth"]))           # grader frame (skill frame): x_nm - ox
centre = np.array(z["centre"]); offset = np.array(z["offset"])
a = z[key].astype(float); H = a.shape[0]; px = 3006.49877956964 / H; c0 = (H - 1) / 2
th = math.radians(83.75)
Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([1, -1])
Rinv = np.linalg.inv(Rm)
T = np.array([[p["x"], p["y"]] for p in truth]); TD = np.array([p["d"] for p in truth])
tree = cKDTree(T[TD > 5])
dets, info = sk._detect(a, px, params["size_nm"][0], params["size_nm"][1])
rows = []
for dd in dets:
    if dd["cut"]:
        continue
    d_eq, asp, kind = sk._measure(dd, px)
    q = np.array([(dd["col"] - c0) * px, (dd["row"] - c0) * px])
    X = centre + Rinv @ q                      # skill frame
    rows.append((X[0], X[1], d_eq, asp, dd["z"], kind))
R = np.array([[r[0], r[1]] for r in rows])
dd_, _ = tree.query(R)
print("seed", seed, "skill-frame test vs grader truth: n", len(R), "frac within 15 nm %.2f, median NN %.1f" % (np.mean(dd_ < 15), np.median(dd_)))
# same against mtruth objects (true frame)
P = np.array([[p["x_nm"], p["y_nm"]] for p in mt["objects"]["particles"]])
cen = np.array(mt["centre_nm"])
R2 = np.array([cen + Rinv @ np.array([(dd["col"] - c0) * px, (dd["row"] - c0) * px]) for dd in dets if not dd["cut"]])
t2 = cKDTree(P)
d2, _ = t2.query(R2)
print("true-frame test vs mtruth: frac within 15 nm %.2f" % np.mean(d2 < 15))
print("offset", offset, "centre", centre, "mtruth centre", cen, "centre+offset", centre + offset)
# shift between the two truth lists: grader truth + offset vs mtruth positions for the first particles
G0 = T[TD > 5] + offset
t3 = cKDTree(P)
dd3, _ = t3.query(G0[:200])
print("grader truth(+offset) vs mtruth positions NN median %.2f" % np.median(dd3))
