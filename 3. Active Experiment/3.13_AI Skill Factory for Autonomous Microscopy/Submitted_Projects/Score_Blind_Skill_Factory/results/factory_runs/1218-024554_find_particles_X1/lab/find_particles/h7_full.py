"""h7: offline full-pipeline evaluation (saved tiles of h1) of a skill file, grader-style F1."""
import sys, pickle, math, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
path = sys.argv[1]
seed = int(sys.argv[2])
spec = importlib.util.spec_from_file_location("sx", path)
sx = importlib.util.module_from_spec(spec); spec.loader.exec_module(sx)
D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
res0 = D["res"]; px = res0["pixel_nm"] * 1e-9; pxn = px * 1e9
x0, y0 = res0["x0y0"]
ij = D["tile_ij"]
pre = D["preps"]
tiles = [dict(ij=ij[0], x=pre[0].astype(float))]
ref = pre[1].astype(float)
for k in range(1, len(ij)):
    tiles.append(dict(ij=ij[k], x=pre[k + 1].astype(float)))
params = D["params"]
W0 = sx._detect(tiles[0]["x"], px); R0 = sx._detect(ref, px)
e_all, e_dark, n_pairs, n_dark = sx._calibrate_e(W0, R0, pxn)
e_all = max(e_all, 0.0); e_dark = max(e_dark, 0.0) if e_dark is not None else None
infl_w = None
if hasattr(sx, "_calibrate_rod") and params["aspect"][1] > 1.6:
    dw, nrp = sx._calibrate_rod(W0, R0)
    if dw is not None and nrp >= sx.MIN_PAIRS and dw > 0:
        sw, sr = math.sqrt(2.0), math.sqrt(0.6)
        infl_w = dw * (float(sys.argv[3]) if len(sys.argv) > 3 else sw / (sw - sr))
    print("rod pairs", nrp, "dW", dw, "infl_w", infl_w)
if infl_w is not None:
    out = sx._analyse(tiles, px, 1024, x0, y0, params["size_nm"], params["aspect"], e_all, e_dark, True, infl_w)
else:
    out = sx._analyse(tiles, px, 1024, x0, y0, params["size_nm"], params["aspect"], e_all, e_dark, True)
T = D["T"]
def asp(p):
    s = p["size"]
    return s["L"] / s["d"] if "L" in s else 1.0
ps = [p for p in T if params["size_nm"][0] <= p["eqd"] <= params["size_nm"][1] and params["aspect"][0] <= asp(p) <= params["aspect"][1]
      and abs(p["x"] - x0 * 1e9) <= 3000 and abs(p["y"] - y0 * 1e9) <= 3000]
found = out["positions_nm"]
used = set(); tp = 0
for x, y in found:
    for i, p in enumerate(ps):
        if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["eqd"] + 5:
            used.add(i); tp += 1; break
P = tp / len(found) if found else 0.0; R = tp / len(ps) if ps else 1.0
f1 = 2 * P * R / (P + R) if P + R else 0.0
print("seed %d %s e_all %.1f true %d found %d matched %d P %.2f R %.2f F1 %.3f | linked %d rms %.2f" % (
    seed, params, e_all, len(ps), len(found), tp, P, R, f1, out["tiles_linked"], out["registration_rms_px"]))
