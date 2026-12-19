"""h3: measured blob size vs true size as a function of defocus (series of the start tile)."""
import sys, pickle, math, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)

seed = int(sys.argv[1])
D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
res = D["res"]; M = np.array(res["image_to_stage"]); px = res["pixel_nm"] * 1e-9; pxn = px * 1e9
x0, y0 = res["x0y0"]
n = 1024
T = D["T"]
for p in T:
    v = np.array([p["x"] - x0 * 1e9, p["y"] - y0 * 1e9])
    p["pix"] = v @ np.linalg.inv(M) / pxn + (n - 1) / 2
    s = p["size"]
    p["asp"] = s["L"] / s["d"] if "L" in s else 1.0
P = np.array([p["pix"] for p in T])
print("seed", seed, D["params"], "e", res["fringe_inflation_nm"])
_s, _pk, _ncc = s2._shift(D["preps"][0].astype(float), s2._prep(D["series"][-2.0].astype(float)))
SH0 = np.array(_s, float); print("tile0->series(-2.0) shift", SH0, "peak %.1f ncc %.2f" % (_pk, _ncc))
for off in sorted(D["series"]):
    img = D["series"][off].astype(float)
    x = s2._prep(img)
    dets = s2._detect(x, px)
    dp = np.array([[d[0], d[1]] for d in dets])
    shift = SH0 + (0 if off == -2.0 else 0)
    # refine by the median offset of near pairs
    for _ in range(2):
        offs = []
        for d in dp:
            dd = P + shift - d
            r = np.hypot(dd[:, 0], dd[:, 1]); j = int(np.argmin(r))
            if r[j] < 6: offs.append(dd[j])
        if len(offs) > 10: shift = shift - np.median(np.array(offs), axis=0)
    shift = -shift
    out = {"round": [], "rod": []}
    # isolated matches: det nearest to truth (within 6 px) and truth nearest to det
    for p in T:
        if not (30 < p["pix"][0] - shift[0] < n - 30 and 30 < p["pix"][1] - shift[1] < n - 30):
            continue
        dd = np.hypot(dp[:, 0] - (p["pix"][0] - shift[0]), dp[:, 1] - (p["pix"][1] - shift[1]))
        j = int(np.argmin(dd))
        if dd[j] > 6:
            continue
        # isolation: no other truth within 12 px of this truth
        q = np.hypot(P[:, 0] - p["pix"][0], P[:, 1] - p["pix"][1])
        if (q < 15).sum() > 1:
            continue
        d = dets[j]
        if "L" in p["size"]:
            out["rod"].append((p["size"]["d"], p["size"]["L"], p["eqd"], d[7], d[6], d[2], d[3], d[4], d[5]))
        else:
            out["round"].append((p["eqd"], 1.0 if p["shape"] == "sphere" else 0.0, d[2], d[3], d[4], d[5]))
    R = np.array(out["round"]); Q = np.array(out["rod"])
    msg = "off %+.1f um (true df %7.0f nm) shift(%.0f,%.0f) ndet %d" % (off, D["true_df"][off], shift[0], shift[1], len(dets))
    if len(Q):
        big = Q[Q[:, 0] >= 8]
        msg += " | rods n=%d: med(Wx-d) %.1f med(Lx-L) %.1f | med(dA-eqd) %.1f" % (len(Q), np.median(Q[:, 3] - Q[:, 0]), np.median(Q[:, 4] - Q[:, 1]), np.median(Q[:, 5] - Q[:, 2]))
        if len(big) > 3:
            msg += " | d>=8: Wx-d %.1f (IQR %.1f) Lx-L %.1f (IQR %.1f)" % (np.median(big[:, 3] - big[:, 0]), np.subtract(*np.percentile(big[:, 3] - big[:, 0], [75, 25])), np.median(big[:, 4] - big[:, 1]), np.subtract(*np.percentile(big[:, 4] - big[:, 1], [75, 25])))
    if len(R):
        sph = R[R[:, 1] == 1]; cub = R[R[:, 1] == 0]
        msg += " | round n=%d: sph dA-eqd %.1f (n=%d, IQR %.1f) cube dA-eqd %.1f (n=%d, IQR %.1f)" % (
            len(R), np.median(sph[:, 2] - sph[:, 0]) if len(sph) else np.nan, len(sph), np.subtract(*np.percentile(sph[:, 2] - sph[:, 0], [75, 25])) if len(sph) > 3 else np.nan,
            np.median(cub[:, 2] - cub[:, 0]) if len(cub) else np.nan, len(cub), np.subtract(*np.percentile(cub[:, 2] - cub[:, 0], [75, 25])) if len(cub) > 3 else np.nan)
    print(msg, flush=True)
