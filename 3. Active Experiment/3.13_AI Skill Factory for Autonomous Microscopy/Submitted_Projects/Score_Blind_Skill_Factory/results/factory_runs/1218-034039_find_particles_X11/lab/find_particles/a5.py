import json, math
import numpy as np
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
for seed in (2, 392):
    z = np.load(LAB + "h4_seed%d.npz" % seed, allow_pickle=True)
    truth = json.loads(str(z["truth"])); out = json.loads(str(z["out"])); params = json.loads(str(z["params"]))
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    T = np.array([[t["x"], t["y"]] for t in truth]); D = np.array([t["d"] for t in truth]); A = np.array([t["asp"] for t in truth])
    poses = np.array(out["tile_poses_nm"]); x0 = poses[0]
    Pp = np.array(out["positions_nm"])
    wanted = (D >= lo) & (D <= hi) & (A >= alo) & (A <= ahi) & (np.abs(T[:, 0] - x0[0]) <= 3000) & (np.abs(T[:, 1] - x0[1]) <= 3000)
    wi = np.where(wanted)[0]
    used = set(); matched = np.zeros(len(Pp), bool)
    for k, (x, y) in enumerate(Pp):
        for i in wi:
            if i not in used and math.hypot(T[i, 0] - x, T[i, 1] - y) <= 0.5 * D[i] + 5:
                used.add(i); matched[k] = True; break
    print("seed", seed, "true", len(wi), "found", len(Pp), "matched", matched.sum())
    r = np.hypot(Pp[:, 0] - x0[0], Pp[:, 1] - x0[1])
    rt = np.hypot(T[wi, 0] - x0[0], T[wi, 1] - x0[1])
    isused = np.array([i in used for i in wi])
    for a, b in ((0, 1000), (1000, 2000), (2000, 3000), (3000, 4300)):
        s = (r >= a) & (r < b); st = (rt >= a) & (rt < b)
        print("  r %d-%d: found %d prec %.2f | true %d recall %.2f" % (a, b, s.sum(), matched[s].mean() if s.sum() else 0, st.sum(), isused[st].mean() if st.sum() else 0))
    # per tile: nearest-tile based
    tp = np.array(out["tile_poses_nm"]); print("  tile poses", tp.round(0).tolist()); print("  reg q", out["tile_reg_quality"])
    # per-tile precision (assign returned to nearest tile centre)
    near = np.argmin(np.hypot(Pp[:, None, 0] - tp[None, :, 0], Pp[:, None, 1] - tp[None, :, 1]), axis=1)
    for ti in range(len(tp)):
        s = near == ti
        print("   tile %d: returned %d prec %.2f" % (ti, s.sum(), matched[s].mean() if s.sum() else 0))
    # systematic offset of matched pairs per tile? (displacement returned - truth) for near matches within 60 nm of any wanted
    offs = []
    for k, (x, y) in enumerate(Pp):
        dd = np.hypot(T[wi, 0] - x, T[wi, 1] - y); j = int(np.argmin(dd))
        if dd[j] < 40:
            offs.append((near[k], x - T[wi[j], 0], y - T[wi[j], 1]))
    offs = np.array(offs)
    for ti in range(len(tp)):
        s = offs[:, 0] == ti
        if s.sum() > 3:
            print("   tile %d: n %d median offset (%.1f, %.1f) nm" % (ti, s.sum(), np.median(offs[s, 1]), np.median(offs[s, 2])))
    print("  cal", {k: out.get(k) for k in ("rotation_deg", "stage_axes_skew_deg", "stage_gain_xy", "cal_quality", "n_images", "defocus_scan_contrast", "defocus_lowest_contrast_nm", "defocus_offset_nm", "median_duplicate_offset_nm", "registration_failures")})
