"""Offline: per-tile position residuals of detections vs truth in the skill frame (full run of try2 on seed 204)."""
import sys, json, math, importlib.util
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import load, RUN, LAB
S = load(RUN + "try2/skill.py")
D = np.load(LAB + "l4e1_seed204.npz")
J = json.load(open(LAB + "l4e1_seed204.json"))
res = J["res"]
tr = D["truth"]
print("truth", tr.shape, "n_big", D["n_big"])
names = [k for k in D.files if k.startswith("img")]
for k in names:
    print(k, D[k].shape, D["pxs" + k[3:]])
G1 = np.array(res["G_matrix_tile_mag"])
Gn1, *_ = S._frame_matrix(G1)
Ginv = np.linalg.inv(Gn1)
poses = np.array(res["tile_poses_nm"])
# tiles = the 2048 images in order (the first 2048 image = tile 0), identify by shape
tile_imgs = [D[k].astype(float) for k in names if D[k].shape[0] == 2048]
print("tile images", len(tile_imgs))
x0 = D["start"]
LO, HI = 10.0, 30.0
want = (tr[:, 2] >= LO) & (tr[:, 2] <= HI) & (tr[:, 3] <= 1.6)
print("wanted truth", want.sum(), "total truth", len(tr))
for ti, (a, pose) in enumerate(zip(tile_imgs, poses)):
    px = float(D["pxs" + str(names.index([k for k in names if D[k].shape[0] == 2048][ti]))][0]) if False else 2.70465353
    dets, info = S._detect(a, px, LO, closing=3)
    c0 = (2048 - 1) / 2.0
    pos = []
    for dd in dets:
        if dd["cut"]:
            continue
        q = np.array([(dd["col"] - c0) * px, (dd["row"] - c0) * px])
        X = pose + Ginv @ q
        pos.append((X[0], X[1], dd["area"]))
    pos = np.array(pos)
    # nearest truth (all round with d<=40) for each detection: displacement vector
    cand = tr[(tr[:, 3] <= 1.6) & (tr[:, 2] >= 8) & (tr[:, 2] <= 40)]
    disp = []
    for x, y, a_ in pos:
        d = np.hypot(cand[:, 0] - x, cand[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] < 30.0:
            disp.append((cand[j, 0] - x, cand[j, 1] - y))
    disp = np.array(disp)
    print("tile", ti, "pose", pose, "n det", len(pos), "n near truth(<30nm)", len(disp),
          "median disp (truth-det) x %.1f y %.1f ; mad x %.1f y %.1f" % (
              np.median(disp[:, 0]), np.median(disp[:, 1]),
              1.4826 * np.median(np.abs(disp[:, 0] - np.median(disp[:, 0]))),
              1.4826 * np.median(np.abs(disp[:, 1] - np.median(disp[:, 1])))))
