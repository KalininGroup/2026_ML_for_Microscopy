"""Offline (no twin): label each detection of the loop3/try1 detector on the recorded tiles of seed 238 / 65 against
ground truth, to see which kind of detection is wrong (depth, size, aspect, local noise)."""
import importlib.util, math, pickle, sys
import numpy as np

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l3_det%d.pkl" % seed, "rb"))
rows, T, E, A, want, pix = D["rows"], D["T"], D["E"], D["A"], D["want"], D["pix"]
lo, hi, amin, amax = D["lo"], D["hi"], D["amin"], D["amax"]
print("seed", seed, "n rows", len(rows), "wanted", int(want.sum()), "of", len(T), "particles; lo hi", lo, hi, amin, amax)
for o in rows:
    o["eqd"], o["asp"] = mod._size(o, pix, o["s_px"])
# nearest true particle (any) for each detection
from scipy.spatial import cKDTree
tree = cKDTree(T)
P = np.array([o["pos"] for o in rows])
dist, idx = tree.query(P)
for o, d, i in zip(rows, dist, idx):
    o["near"] = i
    o["hit"] = d <= 0.5 * E[i] + 5
    o["hit_w"] = o["hit"] and bool(want[i])
dep = np.array([o["depth"] for o in rows])
hit = np.array([o["hit"] for o in rows])
hitw = np.array([o["hit_w"] for o in rows])
print("detections that hit ANY true particle: %d / %d; hit a wanted one: %d" % (hit.sum(), len(rows), hitw.sum()))
# how many wanted particles have at least one detection of any depth
Wi = np.where(want)[0]
have = set(o["near"] for o in rows if o["hit_w"])
print("wanted particles with >=1 detection (any depth):", len(have), "of", len(Wi))
for dm in (3.0, 4.5, 5.5, 7, 9, 12, 16):
    sel = dep >= dm
    hw = set(o["near"] for o, s in zip(rows, sel) if s and o["hit_w"])
    print("depth>=%.1f: n %d, hit-any %d, wanted covered %d (%.2f), hit-unwanted %d, no-particle %d" % (
        dm, sel.sum(), (sel & hit).sum(), len(hw), len(hw) / len(Wi),
        (sel & hit & ~hitw).sum(), (sel & ~hit).sum()))
# wanted particle properties: size / aspect / shape and whether detected
sh = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))["particles"]
cnt = {}
for i in Wi:
    k = sh[i]["shape"]
    cnt.setdefault(k, [0, 0])
    cnt[k][0] += 1
    cnt[k][1] += int(i in have)
print("wanted by shape [n, detected]:", cnt)
# for the detections that are not on any particle: size / aspect / depth distribution
nop = [o for o in rows if not o["hit"] and o["depth"] >= (5.5 if amax > 2.1 else 4.5)]
print("deep, no particle:", len(nop))
if nop:
    print(" eqd pct 10/50/90", np.percentile([o["eqd"] for o in nop], [10, 50, 90]).round(1),
          "asp", np.percentile([o["asp"] for o in nop], [10, 50, 90]).round(1),
          "depth", np.percentile([o["depth"] for o in nop], [10, 50, 90]).round(1))
wd = [o for o in rows if o["hit_w"] and o["depth"] >= (5.5 if amax > 2.1 else 4.5)]
print("deep, wanted hit:", len(wd))
if wd:
    print(" eqd pct 10/50/90", np.percentile([o["eqd"] for o in wd], [10, 50, 90]).round(1),
          "asp", np.percentile([o["asp"] for o in wd], [10, 50, 90]).round(1),
          "depth", np.percentile([o["depth"] for o in wd], [10, 50, 90]).round(1))
ud = [o for o in rows if o["hit"] and not o["hit_w"] and o["depth"] >= (5.5 if amax > 2.1 else 4.5)]
print("deep, unwanted-particle hit:", len(ud))
if ud:
    print(" eqd pct 10/50/90", np.percentile([o["eqd"] for o in ud], [10, 50, 90]).round(1),
          "true eqd of them", np.percentile([E[o["near"]] for o in ud], [10, 50, 90]).round(1),
          "true asp", np.percentile([A[o["near"]] for o in ud], [10, 50, 90]).round(1))
print("true particle eqd distribution (all):", np.percentile(E, [5, 25, 50, 75, 95]).round(1), "asp", np.percentile(A, [5, 25, 50, 75, 95]).round(1))
print("missed wanted (not detected at all): eqd", np.round(sorted(E[[i for i in Wi if i not in have]])[:20], 1))
