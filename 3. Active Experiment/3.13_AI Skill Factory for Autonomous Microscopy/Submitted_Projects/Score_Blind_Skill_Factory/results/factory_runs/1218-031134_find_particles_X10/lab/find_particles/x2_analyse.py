"""Replay try1 detection on recorded tiles; classify every returned / detected object against the truth."""
import importlib.util, pickle, sys, math, collections
import numpy as np
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try1", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "x2_seed%d.pkl" % seed, "rb"))
    out, prm = d["out"], d["params"]
    lo, hi = prm["size_nm"]
    amin, amax = prm["aspect"]
    tiles = [r for r in d["rec"] if r["n"] >= 1024]
    offs = out["tile_offsets_px"]
    I2S = np.array(out["image_to_stage"])
    pix = out["pixel_nm"]
    parts = d["particles"]
    P = np.array([[p["x"] - d["start"][0], p["y"] - d["start"][1]] for p in parts])   # start-relative (skill frame)
    # check frame: out positions are x0n + pos ; truth x is skill frame (stage readout frame)
    kinds = collections.Counter(tuple(sorted(p["size"].keys())) for p in parts)
    print("seed", seed, prm, "ntiles", len(tiles), "true all", len(parts), dict(kinds))
    want = [p for p in parts if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
    print("  wanted", len(want))
    k_det = mod.SEED_K if amax < 2.1 else mod.SEED_K_ELONG
    min_d = max(lo * 0.8, 3.0)
    centre = (tiles[0]["data"].shape[0] - 1) / 2.0
    dets = []
    for t, off in zip(tiles, offs):
        ds, s_px = mod._detect(t["data"].astype(float), pix, min_d, k_det)
        for o in ds:
            q = np.array([o["x"] - centre, o["y"] - centre]) + np.array(off)
            o["pos"] = pix * (I2S @ q)
            o["s_px"] = s_px
            dets.append(o)
    dmin = k_det * (mod.DEPTH_FACTOR_ELONG if amax >= 2.1 else mod.DEPTH_FACTOR)
    dets = [o for o in dets if o["edge"] > 1 and o["depth"] >= dmin]
    dets.sort(key=lambda o: -o["edge"])
    kept = []
    for o in dets:
        o["eqd"], o["asp"] = mod._size(o, pix, o["s_px"])
        if any(math.hypot(*(o["pos"] - kk["pos"])) < max(6.0, 0.5 * min(o["eqd"], kk["eqd"])) for kk in kept):
            continue
        kept.append(o)
    dets = [o for o in kept if abs(o["pos"][0]) <= 3000 and abs(o["pos"][1]) <= 3000]
    rows = []
    for o in dets:
        o["eqd"], o["asp"] = mod._size(o, pix, o["s_px"])
        dd = np.hypot(P[:, 0] - o["pos"][0], P[:, 1] - o["pos"][1])
        j = int(np.argmin(dd))
        p = parts[j]
        tol = 0.5 * p["eqd"] + 5
        near = dd[j] <= tol
        wanted = near and lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax
        o["cls"] = "wanted" if wanted else ("unwanted" if near else "none")
        o["t_eqd"], o["t_asp"] = (p["eqd"], p["asp"]) if near else (None, None)
        o["t_dist"] = dd[j]
        rows.append(o)
    print("  detections in box", len(rows), collections.Counter(o["cls"] for o in rows))
    # returned under the try1 rule
    ret = [o for o in rows if 0.85 * lo <= o["eqd"] <= 1.1 * hi and 0.7 * amin <= o["asp"] <= 1.3 * amax]
    print("  returned (try1 rule)", len(ret), collections.Counter(o["cls"] for o in ret))
    for cls in ("wanted", "unwanted", "none"):
        r = [o for o in ret if o["cls"] == cls]
        if not r:
            continue
        f = lambda k: np.percentile([o[k] for o in r], [10, 50, 90]).round(2)
        print("   ", cls, "n", len(r), "eqd", f("eqd"), "asp", f("asp"), "depth", f("depth"), "area", f("area"), "edge", f("edge"))
        if cls == "unwanted":
            tt = np.array([[o["t_eqd"], o["t_asp"]] for o in r])
            print("      true eqd pct", np.percentile(tt[:, 0], [10, 50, 90]).round(1), "true asp pct", np.percentile(tt[:, 1], [10, 50, 90]).round(2))
    # recall ceiling: wanted true particles that have any detection within tolerance
    hit = 0
    for p in want:
        dd = [math.hypot(o["pos"][0] - (p["x"] - d["start"][0]), o["pos"][1] - (p["y"] - d["start"][1])) for o in rows]
        if dd and min(dd) <= 0.5 * p["eqd"] + 5:
            hit += 1
    print("  wanted with any detection nearby:", hit, "/", len(want))
    # size-measure bias for wanted
    w = [o for o in rows if o["cls"] == "wanted"]
    if w:
        r = np.array([[o["eqd"] / o["t_eqd"], o["asp"] / o["t_asp"], o["t_eqd"], o["t_asp"]] for o in w])
        print("  wanted: measured/true eqd pct", np.percentile(r[:, 0], [10, 50, 90]).round(2), " asp ratio", np.percentile(r[:, 1], [10, 50, 90]).round(2))
    pickle.dump(rows, open(LAB + "x2_rows_%d.pkl" % seed, "wb"))
