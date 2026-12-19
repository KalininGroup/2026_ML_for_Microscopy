"""Seed 413 (compact 40-120 nm): how recall / precision depend on depth factor, detection smoothing and seed threshold.
Replays detection on the recorded tiles of x2_seed413.pkl."""
import importlib.util, pickle, sys, math
import numpy as np
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "x2_seed%d.pkl" % seed, "rb"))
out, prm = d["out"], d["params"]
lo, hi = prm["size_nm"]
amin, amax = prm["aspect"]
tiles = [r for r in d["rec"] if r["n"] >= 1024]
I2S = np.array(out["image_to_stage"])
pix = out["pixel_nm"]
parts = d["particles"]
P = np.array([[p["x"] - d["start"][0], p["y"] - d["start"][1]] for p in parts])
want = [i for i, p in enumerate(parts) if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
centre = (tiles[0]["data"].shape[0] - 1) / 2.0
for k_det, scap in [(3.0, 3.0), (3.0, 6.0), (2.5, 6.0)]:
    mod.S_CAP = scap
    dets = []
    for t, off in zip(tiles, out["tile_offsets_px"]):
        ds, s_px = mod._detect(t["data"].astype(float), pix, max(lo * 0.8, 3.0), k_det)
        for o in ds:
            q = np.array([o["x"] - centre, o["y"] - centre]) + np.array(off)
            o["pos"] = pix * (I2S @ q)
            o["s_px"] = s_px
            o["eqd"], o["asp"] = mod._size(o, pix, s_px)
            dets.append(o)
    dets = [o for o in dets if o["edge"] > 1]
    print("k_det", k_det, "S_CAP", scap, "s_px", round(s_px, 2), "ndet", len(dets), flush=True)
    for dmin in (0.0, 3.5, 4.5, 6.0, 8.0):
        sel = [o for o in dets if o["depth"] >= dmin]
        sel.sort(key=lambda o: -o["edge"])
        kept = []
        for o in sel:
            if any(math.hypot(*(o["pos"] - kk["pos"])) < max(6.0, 0.5 * min(o["eqd"], kk["eqd"])) for kk in kept):
                continue
            kept.append(o)
        ret = [o for o in kept if abs(o["pos"][0]) <= 3000 and abs(o["pos"][1]) <= 3000 and 0.85 * lo <= o["eqd"] <= 1.1 * hi
               and 0.7 * amin <= o["asp"] <= 1.3 * amax]
        used, tp = set(), 0
        for o in ret:
            for i in want:
                if i in used:
                    continue
                p = parts[i]
                if math.hypot(P[i, 0] - o["pos"][0], P[i, 1] - o["pos"][1]) <= 0.5 * p["eqd"] + 5:
                    used.add(i)
                    tp += 1
                    break
        prec = tp / max(len(ret), 1)
        rec = tp / len(want)
        print("   depth>=%.1f  returned %d matched %d  prec %.2f rec %.2f f1 %.3f" % (dmin, len(ret), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)), flush=True)
