import sys, json, math, importlib.util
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
print("raw peaks", npk, "dets", len(dets), "sig", sig)


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


xs = np.array([p["x_nm"] for p in P]); ys = np.array([p["y_nm"] for p in P])
deq = np.array([p["equivalent_diameter_nm"] for p in P]); asps = np.array([aspect(p) for p in P])
pops = np.array([p["population"] for p in P])
dx = (xs - cx) / px; dy = (ys - cy) / px
col = M[0, 0] * dx + M[0, 1] * dy + n / 2 + sc
row = M[1, 0] * dx + M[1, 1] * dy + n / 2 + sr
wanted = (deq >= 40) & (deq <= 120) & (asps >= 1.0) & (asps <= 1.6)
inb = (col > 20) & (col < n - 20) & (row > 20) & (row < n - 20)
rows = []
for dd in dets:
    dist = np.hypot(col - dd["col"], row - dd["row"]) * px
    tol = 0.5 * deq + 5
    j = np.where(dist <= tol)[0]
    lab = "none"; tp = ""
    if len(j):
        jj = j[np.argmin(dist[j])]
        lab = "W" if wanted[jj] else pops[jj][:2] + ("%.0f" % deq[jj])
        tp = "%.0f" % deq[jj]
    rows.append((lab, dd))
from collections import Counter
print(Counter(r[0][:2] if r[0] != "W" else "W" for r in rows))
# among detections matched to wanted: stats; among others
def stat(sel, name):
    if not sel:
        print(name, 0); return
    for k in ("eq", "d_mf", "d_area", "aspect", "rect", "z", "area_px"):
        v = np.array([r[1][k] for r in sel])
        print("  %s %s: median %.2f  p10 %.2f p90 %.2f" % (name, k, np.median(v), np.percentile(v, 10), np.percentile(v, 90)))
    print("  %s weak %.2f interior %.2f edge %.2f" % (name, np.mean([r[1]["weak"] for r in sel]), np.mean([r[1]["interior"] for r in sel]), np.mean([r[1]["edge"] for r in sel])))
W = [r for r in rows if r[0] == "W"]
O_ = [r for r in rows if r[0] not in ("W",)]
print("wanted-matched dets:", len(W), " of in-frame wanted", int((wanted & inb).sum()))
stat(W, "W")
stat([r for r in rows if r[0][:2] in ("Mg",)], "MgO other")
stat([r for r in rows if r[0][:2] in ("Au",)], "Au")
stat([r for r in rows if r[0][:2] in ("Zn",)], "ZnO")
stat([r for r in rows if r[0] == "none"], "none")
# size filter as in try1: lo <= eq <= hi and aspect window
pas = [r for r in rows if 40 <= r[1]["eq"] <= 120 and 1.0 <= r[1]["aspect"] <= 1.6 * 1.25 and not r[1]["weak"]]
print("pass size filter:", len(pas), "of which W:", sum(1 for r in pas if r[0] == "W"))
# what a perfect size oracle would do: detections with true particle (any) matched: how many wanted are detected as any
print("MgO cubes detected (any size):", sum(1 for r in rows if r[0][:2] == "Mg" or r[0] == "W"))
# eq of detections vs true deq for matched MgO
pairs = []
for lab, dd in rows:
    dist = np.hypot(col - dd["col"], row - dd["row"]) * px
    j = np.where(dist <= 0.5 * deq + 5)[0]
    if len(j):
        jj = j[np.argmin(dist[j])]
        if pops[jj] == "MgO cube":
            pairs.append((deq[jj], dd["eq"], dd["d_area"], dd["d_mf"], dd["z"], dd["weak"]))
pairs = np.array(pairs)
print("MgO matched pairs", len(pairs))
if len(pairs):
    for lo_, hi_ in ((0, 30), (30, 40), (40, 50), (50, 70), (70, 130)):
        s = (pairs[:, 0] >= lo_) & (pairs[:, 0] < hi_)
        if s.any():
            print("true deq %d-%d n=%d: eq median %.1f, d_area %.1f, d_mf %.1f z %.1f" % (lo_, hi_, s.sum(), np.median(pairs[s, 1]), np.median(pairs[s, 2]), np.median(pairs[s, 3]), np.median(pairs[s, 4])))
# all true MgO in-frame: number per size bin and fraction detected
for lo_, hi_ in ((0, 30), (30, 40), (40, 50), (50, 70), (70, 130)):
    s = (pops == "MgO cube") & inb & (deq >= lo_) & (deq < hi_)
    print("true MgO deq %d-%d in frame: %d" % (lo_, hi_, s.sum()))
