import json, sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
P = np.load(LAB + "l3_truth204.npy")
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
G1 = np.array(J["G_matrix_tile_mag"])
Gn1, _, _, _ = S._frame_matrix(G1)
pose0 = np.array(J["tile_poses_nm"][0])
d = np.load(LAB + "l3e1_seed204.npz")
px = 2.70465353
c0 = 1023.5
q = (P[:, :2] - pose0) @ Gn1.T
col = np.rint(q[:, 0] / px + c0).astype(int)
row = np.rint(q[:, 1] / px + c0).astype(int)
inside = (col > 60) & (col < 1988) & (row > 60) & (row < 1988)
sizes = P[:, 2]; asp = P[:, 3]
groups = {"wanted 10-14": (sizes >= 10) & (sizes < 14) & (asp <= 1.6), "wanted 14-20": (sizes >= 14) & (sizes < 20) & (asp <= 1.6),
          "wanted 20-30": (sizes >= 20) & (sizes <= 30) & (asp <= 1.6), "round 30-45": (sizes > 30) & (sizes <= 45) & (asp <= 1.6),
          "round >45": (sizes > 45) & (asp <= 1.6), "small <10": (sizes < 10)}
rng = np.random.default_rng(0)
for nm in ["zero", "less1500", "skill", "more1500"]:
    im = d["t11_" + nm]
    r = S._prep(im)
    lit = S._lit_mask(im)
    print("==", nm)
    for sm in (1.0, 2.0, 3.5):
        g = ndi.gaussian_filter(r, sm)
        gl = g[lit]
        sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
        # min of g in a small neighbourhood (radius ~ half the size + 2 px) around each truth position
        mn = ndi.minimum_filter(g, size=int(2 * sm) + 3)
        line = "sm %.1f sigma %.5f:" % (sm, sg)
        for gn, sel in groups.items():
            s = sel & inside
            vals = -mn[row[s], col[s]] / sg
            line += "  %s n%d med z %.1f frac>4 %.2f |" % (gn, s.sum(), np.median(vals), (vals > 4).mean())
        rr = rng.integers(60, 1988, (400, 2))
        vals = -mn[rr[:, 0], rr[:, 1]] / sg
        line += "  random med z %.1f frac>4 %.2f" % (np.median(vals), (vals > 4).mean())
        print(line)
