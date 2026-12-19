import json, math, importlib.util
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_t2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = 175
d = json.load(open(LAB + "exp22_last_s%d.json" % seed))
P = d["objects"]["particles"]
cx, cy = d["centre_nm"]; px = d["px_nm"]; n = d["n"]
o = json.load(open(LAB + "ana21_orient_s%d.json" % seed))
M = np.array(o["M"]); sr, sc = o["shift"]
im = np.load(LAB + "exp22_full_s%d.npy" % seed).astype(float)
dets, sig, npk = mod._detect(im, px, 40.0, 120.0)


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


xs = np.array([p["x_nm"] for p in P]); ys = np.array([p["y_nm"] for p in P])
deq = np.array([p["equivalent_diameter_nm"] for p in P]); asps = np.array([aspect(p) for p in P])
dx = (xs - cx) / px; dy = (ys - cy) / px
col = M[0, 0] * dx + M[0, 1] * dy + n / 2 + sc
row = M[1, 0] * dx + M[1, 1] * dy + n / 2 + sr
wanted = (deq >= 40) & (deq <= 120) & (asps >= 1.0) & (asps <= 1.6)
inb = (col > 30) & (col < n - 30) & (row > 30) & (row < n - 30)
sel = [dd for dd in dets if not dd["edge"] and not dd["weak"] and 40 <= dd["eq"] <= 120 and dd["aspect"] <= 2.0]
tp = 0
used = set()
for dd in sel:
    dist = np.hypot(col - dd["col"], row - dd["row"]) * px
    for j in np.argsort(dist):
        if dist[j] > 0.5 * deq[j] + 5:
            break
        if wanted[j] and j not in used:
            used.add(j); tp += 1
            break
nw = int((wanted & inb).sum())
pr, rc = tp / max(len(sel), 1), tp / nw
print("dets", len(dets), "selected", len(sel), "TP", tp, "wanted in frame", nw, "prec %.2f rec %.2f F1 %.2f" % (pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
