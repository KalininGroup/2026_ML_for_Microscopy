import importlib.util, json, sys, math
import numpy as np
from scipy import ndimage as ndi

BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try1/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)

seed = int(sys.argv[1])
z = np.load(LAB + "seed%d.npz" % seed, allow_pickle=True)
imgs = list(z["imgs"]); px = z["px"]; truth = json.loads(str(z["truth"])); params = json.loads(str(z["params"]))
out = json.loads(str(z["out"]))
print(params, "n imgs", len(imgs), [im.shape for im in imgs][:6])

def disc_prep(a, erode=20):
    mk = a > 0.3 * np.percentile(a, 99.5)
    mk = ndi.binary_fill_holes(mk)
    mk = ndi.binary_erosion(mk, iterations=erode)
    w = mk.astype(float)
    s = 20.0
    bg = ndi.gaussian_filter(a * w, s) / (ndi.gaussian_filter(w, s) + 1e-9)
    r = np.where(mk, a / np.maximum(bg, 1e-9) - 1, 0.0)
    return r, mk

ref, cx_, cy_ = imgs[2], imgs[3], imgs[4]
rr, _ = disc_prep(ref)
for name, im in (("x", cx_), ("y", cy_)):
    r2, _ = disc_prep(im)
    d, q = sk._xcorr_shift(rr, r2, max_shift=200)
    print("cal", name, "shift rows, cols (px)", d, "q", q, "px", px[2])
# stage moves commanded 0.2 * field along x and y; readback from the tile poses is not saved: use 0.2*field
field = px[2] * 512
t = 0.2 * field
Sx = np.array([0, 0.0]);
dx, qx = sk._xcorr_shift(rr, disc_prep(cx_)[0], max_shift=200)
dy, qy = sk._xcorr_shift(rr, disc_prep(cy_)[0], max_shift=200)
S = np.array([[dx[1], dy[1]], [dx[0], dy[0]]]) * px[2]
T = np.array([[t, 0], [0, t]])
G = -S @ np.linalg.inv(T)
print("G", G, "svd", np.linalg.svd(G)[1])
U, sv, Vt = np.linalg.svd(G); Gn = U @ Vt
print("det", np.linalg.det(Gn), "rot", math.degrees(math.atan2(Gn[1, 0], Gn[0, 0])))
Ginv = np.linalg.inv(Gn)

# tile 0 (centre, 1024) detection inside the disc
a = imgs[5]; pxt = px[5]
print("tile0 shape", a.shape, "px", pxt)
r, mk = disc_prep(a, erode=12)
dets, sg = sk._detect(np.where(mk, a, np.median(a[mk])), pxt, params["size_nm"][0])
print("n dets", len(dets), "sg", sg)
x0, y0 = [float(v) for v in z["centre"]]
c0 = (a.shape[0] - 1) / 2
tp = [p for p in truth if True]
# truth inside the disc area
tx = np.array([p["x"] for p in tp]); ty = np.array([p["y"] for p in tp])
blur_px = 1.3
matches = 0
rows = []
for dd in dets:
    if dd["touch"]:
        continue
    d_eq, asp = sk._measure(dd, pxt, blur_px)
    q = np.array([(dd["col"] - c0) * pxt, (dd["row"] - c0) * pxt])
    X = np.array([x0, y0]) + Ginv @ q
    dist = np.hypot(tx - X[0], ty - X[1])
    i = int(np.argmin(dist))
    rows.append((X[0], X[1], d_eq, asp, dist[i], tp[i]["d"], tp[i]["asp"], tp[i]["shape"], dd["peak"]))
rows = np.array([r[:6] for r in rows] + [])
print("matched within 15 nm:", int((rows[:, 4] < 15).sum()), "of", len(rows))
ok = rows[rows[:, 4] < 15]
print("median pos err", np.median(rows[:, 4]))
print("d_est vs d_true (first 25):")
for r_ in ok[:25]:
    print("  est %.1f true %.1f   asp est %.2f true %.2f" % (r_[2], r_[5], r_[3], tp[int(np.argmin(np.hypot(tx - r_[0], ty - r_[1])))]["asp"]))
# truth particles within the (eroded) disc: how many are in the disc area -> recall estimate
ys, xs = np.nonzero(mk)
# convert disc pixels to frame
def to_frame(row, col):
    q = np.array([(col - c0) * pxt, (row - c0) * pxt]); return np.array([x0, y0]) + Ginv @ q
cnt = 0
inside = []
for p in tp:
    # inverse mapping: pixel from frame
    q = Gn @ (np.array([p["x"] - x0, p["y"] - y0]))
    col, row = q[0] / pxt + c0, q[1] / pxt + c0
    if 0 <= row < a.shape[0] and 0 <= col < a.shape[1] and mk[int(row), int(col)]:
        inside.append(p)
print("truth particles inside the disc:", len(inside), "; with d>=lo:", sum(1 for p in inside if p["d"] >= params["size_nm"][0]))
