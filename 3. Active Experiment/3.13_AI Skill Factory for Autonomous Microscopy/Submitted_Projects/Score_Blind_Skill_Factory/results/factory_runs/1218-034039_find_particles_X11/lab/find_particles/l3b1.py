"""Offline: per-particle SNR of wanted 10-30 nm cubes vs defocus, using the saved seed 204 11 kx tiles (8 s, 2048 px)."""
import json, sys, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
P = np.load(LAB + "l3_truth204.npy")
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
Gn1, _, _, _ = S._frame_matrix(np.array(J["G_matrix_tile_mag"]))
pose0 = np.array(J["tile_poses_nm"][0])
Z = np.load(LAB + "l3e1_seed204.npz")
dz = float(Z["dz"][0])
print("dz skill", dz)
px = 2.70465353
c0 = 1023.5
q = (P[:, :2] - pose0) @ Gn1.T
tcol, trow = q[:, 0] / px + c0 - 7.0, q[:, 1] / px + c0 + 8.0
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
want = (P[:, 2] >= 10) & (P[:, 2] <= 30) & (P[:, 3] >= 1.0) & (P[:, 3] <= 1.6)
W = np.where(want & inner)[0]
print("wanted", len(W), "d dist", np.percentile(P[W, 2], [0, 25, 50, 75, 100]))
rng = np.random.default_rng(1)
for name in ("skill", "less1500", "more1500", "zero"):
    im = Z["t11_" + name]
    lit = S._lit_mask(im)
    r = np.where(lit, S._prep(im), 0.0)
    out = []
    for sm in (1.0, 2.0, 3.0):
        g = ndi.gaussian_filter(r, sm)
        gl = g[lit]
        sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
        # signal at wanted positions: min of g within 0.5 d + 2 px (dark), relative to sigma
        zs = []
        for i in W:
            rr = int(round(trow[i])); cc = int(round(tcol[i]))
            w = 3
            zs.append(-g[rr - w:rr + w + 1, cc - w:cc + w + 1].min() / sg)
        zs = np.array(zs)
        # null: random positions
        zn = []
        for _ in range(400):
            rr = int(rng.integers(160, 1890)); cc = int(rng.integers(160, 1890))
            zn.append(-g[rr - 3:rr + 4, cc - 3:cc + 4].min() / sg)
        zn = np.array(zn)
        out.append("sm%.0f sg=%.5f z_med=%.1f z75=%.1f frac(z>4)=%.2f | null med %.1f frac>4 %.2f" % (
            sm, sg, np.median(zs), np.percentile(zs, 75), (zs > 4).mean(), np.median(zn), (zn > 4).mean()))
    print(name, "\n   " + "\n   ".join(out))
    # size dependence at sm 1.5
    g = ndi.gaussian_filter(r, 1.5); gl = g[lit]; sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    for lo_, hi_ in ((10, 15), (15, 20), (20, 30)):
        sel = [i for i in W if lo_ <= P[i, 2] < hi_]
        zs = np.array([-g[int(round(trow[i])) - 3:int(round(trow[i])) + 4, int(round(tcol[i])) - 3:int(round(tcol[i])) + 4].min() / sg for i in sel])
        print("      d %d-%d: n=%d z_med %.1f frac z>4 %.2f" % (lo_, hi_, len(sel), np.median(zs), (zs > 4).mean()))
