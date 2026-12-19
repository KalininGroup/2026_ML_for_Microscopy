import json, sys, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
sk = bench()
import mlm3.skills as MS
seed = 204
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = MS._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
P = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], MS._aspect(p)] for p in ps])
np.save(LAB + "l3_truth204.npy", P)
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
G1 = np.array(J["G_matrix_tile_mag"])
Gn1, _, _, _ = S._frame_matrix(G1)
pose0 = np.array(J["tile_poses_nm"][0])
im = np.load(LAB + "l3e1_seed204.npz")["t11_more1500"]
px = 2.70465353
g = ndi.gaussian_filter(S._prep(im), 1.0)
pos = np.array(J["positions_nm"])
c0 = (im.shape[0] - 1) / 2.0
def to_pix(X):
    q = (np.atleast_2d(X) - pose0) @ Gn1.T
    return q[:, 0] / px + c0, q[:, 1] / px + c0   # col, row
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
want = (P[:, 2] >= 10) & (P[:, 2] <= 30) & (P[:, 3] <= 1.6)
tc, tr_ = to_pix(P[:, :2])
fc, fr = to_pix(pos)
r0, c_0, W = 700, 700, 560
fig, ax = plt.subplots(1, 2, figsize=(22, 11))
for a in ax:
    a.imshow(g, cmap="gray", vmin=-0.02, vmax=0.02)
    a.set_xlim(c_0, c_0 + W); a.set_ylim(r0 + W, r0)
for i in range(len(P)):
    col = "lime" if want[i] else ("yellow" if P[i, 2] > 30 else "cyan")
    ax[0].add_patch(plt.Circle((tc[i], tr_[i]), 0.5 * P[i, 2] / px, fill=False, color=col, lw=1))
ax[1].scatter(fc, fr, marker="x", c="red", s=60)
ax[0].set_title("truth: green wanted, yellow d>30, cyan others")
ax[1].set_title("returned (red x)")
plt.tight_layout(); plt.savefig(LAB + "l3a4_overlay.png", dpi=50)
print("ok", pose0, Gn1)
