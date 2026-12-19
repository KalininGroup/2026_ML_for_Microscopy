import json, math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
z = np.load(LAB + "t3d_seed2.npz", allow_pickle=True)
mt = json.loads(str(z["mt"]))
px = mt["px_nm"]; cen = np.array(mt["centre_nm"])
P = mt["objects"]["particles"]
T = np.array([[p["x_nm"], p["y_nm"]] for p in P]); D = np.array([p["equivalent_diameter_nm"] for p in P])
shape = np.array([p["shape"] for p in P])
print("n truth in image", len(P))


def prep(a):
    s = a.shape[0] / 12.0
    bg = ndi.gaussian_filter(a, s)
    return a / bg - 1.0


def detect(a, k=3.0, sm=1.0, mode="abs"):
    r = prep(a)
    g = ndi.gaussian_filter(r, sm)
    sg = 1.4826 * np.median(np.abs(g - np.median(g)))
    if mode == "abs":
        m = np.abs(g) > k * sg
    else:
        m = g < -k * sg
    m = ndi.binary_closing(m, structure=morphology.disk(2))
    m = ndi.binary_fill_holes(m)
    lab = measure.label(m)
    out = []
    for pr in measure.regionprops(lab):
        if pr.area < 15:
            continue
        cy, cx = pr.centroid
        out.append((cx, cy, pr.area, pr.axis_major_length, pr.axis_minor_length, pr.solidity))
    return np.array(out), sg


a = z["img_5000"]
det, sg = detect(a)
print("noise", sg, "ndet", len(det))
rods = (shape == "rod") & (D > 35)
best = None
for mir in (1, -1):
    for th in np.arange(0, 360, 0.5):
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        R = np.array([[c, -s], [s, c]]) @ np.diag([1.0, mir])
        q = (R @ (T[rods] - cen).T).T / px + 512
        # count truth rods with a detection within 8 px
        dd = np.hypot(q[:, None, 0] - det[None, :, 0], q[:, None, 1] - det[None, :, 1]).min(axis=1)
        sc = (dd < 6).sum()
        if best is None or sc > best[0]:
            best = (sc, th, mir, rods.sum())
print("best rotation search", best)
sc, th, mir, _ = best
c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
R = np.array([[c, -s], [s, c]]) @ np.diag([1.0, mir])
np.save(LAB + "a3_R.npy", R)
Q = (R @ (T - cen).T).T / px + 512
inside = (Q[:, 0] > 20) & (Q[:, 0] < 1004) & (Q[:, 1] > 20) & (Q[:, 1] < 1004)
for key in ("img_-2000", "img_-800", "img_0", "img_2000", "img_5000"):
    a = z[key]
    for mode, k in (("abs", 3.0), ("abs", 4.0), ("dark", 3.0)):
        det, sg = detect(a, k=k, mode=mode)
        hit = 0; tot = 0
        cub = (shape == "cube") & inside & (D >= 20) & (D <= 60)
        for i in np.where(cub)[0]:
            tot += 1
            dd = np.hypot(det[:, 0] - Q[i, 0], det[:, 1] - Q[i, 1])
            j = np.argmin(dd)
            if dd[j] * px < 0.5 * D[i] + 5:
                hit += 1
        # false detections: those not within 0.5*D+10 of any truth particle
        far = 0
        for r_ in det:
            dd = np.hypot(Q[:, 0] - r_[0], Q[:, 1] - r_[1]) * px
            if (dd - (0.5 * D + 10)).min() > 0:
                far += 1
        print(key, mode, k, "noise %.4f" % sg, "ndet", len(det), "cube 20-60 recall %d/%d" % (hit, tot), "dets not near any truth", far)
