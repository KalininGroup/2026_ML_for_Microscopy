"""Offline: run the try0 detector on recorded tiles, label detections against ground truth, save features."""
import importlib.util, math, pickle, sys, time
import numpy as np

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, params, rec = d["out"], d["params"], d["rec"]
lo, hi = params["size_nm"]
amin, amax = params["aspect"]
M = np.array(out["image_to_stage"])      # stage = M @ image   (rows as logged: Mm.T)
offs = out["tile_offsets_px"]
x0n, y0n = d["truth"]["centre_nm"]
pix = out["pixel_nm"]
tr = d["particles"]
T = np.array([[p["x"] - x0n, p["y"] - y0n] for p in tr])
E = np.array([p["eqd"] for p in tr])
A = np.array([p["asp"] for p in tr])
want = (E >= lo) & (E <= hi) & (A >= amin) & (A <= amax)
print("seed", seed, "particles in box", len(tr), "wanted", int(want.sum()), "shapes", sorted(set(p["shape"] for p in tr)))
tiles = [r for r in rec if r["data"].shape[0] >= 1024]
print("tiles recorded", len(tiles), [r["data"].shape for r in tiles][:3], "offs", len(offs))
# the first recorded >=1024 images are the tiles (illumination tests are 256/512)
elong = amax >= 2.1
k_det = mod.SEED_K_ELONG if elong else mod.SEED_K
rows = []
t0 = time.time()
for ti, (r, off) in enumerate(zip(tiles, offs)):
    img = r["data"].astype(np.float64)
    ds, s_px = mod._detect(img, pix, max(lo * 0.8, 3.0), k_det)
    centre = (img.shape[0] - 1) / 2.0
    for o in ds:
        q = np.array([o["x"] - centre, o["y"] - centre]) + np.array(off)
        pos = pix * (M @ q)
        o["pos"] = pos
        o["tile"] = ti
        o["s_px"] = s_px
        rows.append(o)
    print("tile", ti, "n det", len(ds), "%.1f s" % (time.time() - t0), flush=True)
pickle.dump(dict(rows=rows, T=T, E=E, A=A, want=want, pix=pix, k_det=k_det, lo=lo, hi=hi, amin=amin, amax=amax),
            open(LAB + "l3_det%d.pkl" % seed, "wb"))
print("saved", len(rows))
