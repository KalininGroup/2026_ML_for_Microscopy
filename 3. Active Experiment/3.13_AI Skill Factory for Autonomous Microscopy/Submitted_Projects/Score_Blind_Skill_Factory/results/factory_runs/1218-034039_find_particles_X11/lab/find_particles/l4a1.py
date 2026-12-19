"""L4 offline 1: look at the saved seed-204 tiles (8 s, 2048 px, several underfocus U) with truth overlay."""
import sys, json, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "<repo>")
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
P = np.load(LAB + "l3_truth204.npy")
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
Gn1, _, _, _ = S._frame_matrix(np.array(J["G_matrix_tile_mag"]))
pose0 = np.array(J["tile_poses_nm"][0])
px = 2.70465353
c0 = 1023.5
q = (P[:, :2] - pose0) @ Gn1.T
tcol, trow = q[:, 0] / px + c0 - 7.0, q[:, 1] / px + c0 + 8.0
print("truth n", len(P), "cols", P.shape)
want = (P[:, 2] >= 10) & (P[:, 2] <= 30) & (P[:, 3] >= 1.0) & (P[:, 3] <= 1.6)
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
print("wanted in tile interior:", (want & inner).sum(), "of wanted", want.sum())
print("d hist of all in tile:", np.histogram(P[inner, 2], bins=[0, 5, 10, 15, 20, 30, 40, 60, 100, 1000])[0])
print("aspect hist all in tile:", np.histogram(P[inner, 3], bins=[0, 1.01, 1.6, 3, 50, 1000])[0])
Z = np.load(LAB + "l3c1_seed204.npz")
print(Z.files)
for key in ("U8000", "U13000"):
    im = Z[key]
    r = np.where(S._lit_mask(im), S._prep(im), 0.0)
    g = ndi.gaussian_filter(r, 1.0)
    r0, c1 = 700, 700
    sz = 300
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    for a_, show in zip(ax, (False, True)):
        a_.imshow(g[r0:r0 + sz, c1:c1 + sz], cmap="gray", vmin=-0.012, vmax=0.012, extent=(c1, c1 + sz, r0 + sz, r0))
        if show:
            for i in np.where(inner)[0]:
                if r0 < trow[i] < r0 + sz and c1 < tcol[i] < c1 + sz:
                    col = "lime" if want[i] else ("yellow" if P[i, 3] < 1.6 else "cyan")
                    a_.add_patch(plt.Circle((tcol[i], trow[i]), P[i, 2] / 2 / px, fill=False, color=col, lw=1))
    fig.savefig(LAB + "l4a1_%s.png" % key, dpi=70)
    plt.close(fig)
