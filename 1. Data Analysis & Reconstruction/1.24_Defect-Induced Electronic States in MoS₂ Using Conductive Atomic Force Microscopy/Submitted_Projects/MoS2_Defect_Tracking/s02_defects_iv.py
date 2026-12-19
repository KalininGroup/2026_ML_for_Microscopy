import json
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import savgol_filter

# --- settings ---
DATASETS = [1, 2, 3, 4]
IN = "work/aligned_%d.npz"
OUT = "results/iv_%d.json"
Z_DETECT = 6.0
MIN_SEP = {1: 15, 2: 15, 3: 60, 4: 60}
CLUSTER_R = {1: 8.0, 2: 8.0, 3: 30.0, 4: 30.0}       # px: detections of one defect across frames
MIN_FRAMES = 15                                      # a defect must recur in >=15 of 82 frames
MIN_SIGNIF = 8                                       # ...and stand out (|t|>=3) at >=8 biases
MERGE_R = {1: 16.0, 2: 16.0, 3: 60.0, 4: 60.0}       # px: merge clusters split by drift
R_DEF = {1: 4, 2: 4, 3: 22, 4: 22}                   # defect disk radius (px): ~1.3 nm / ~0.9 nm
R_BG = {1: (9, 16), 2: (9, 16), 3: (40, 70), 4: (40, 70)}   # background annulus (px)
T_DISTINCT = 3.0       # |t| of the repeat-averaged contrast needed to call a defect distinguishable
SG_WIN = 7             # Savitzky-Golay window over bias points for dI/dV
BORDER = 6

H = 256
yy, xx = np.mgrid[:H, :H]
for ds in DATASETS:
    z = np.load(IN % ds)
    cur = z["cur"]
    cur_r = z["cur_r"]
    zmap = z["z"]
    valid = z["valid"]
    bias = z["bias"]
    measured = z["measured"]
    n = len(bias)
    px_nm = float(z["size_nm"]) / H

    # --- defects without prior knowledge: blobs that recur at one aligned position ---
    pts = []
    for k in range(n):
        a = np.abs(zmap[k])
        pk = (a == maximum_filter(a, size=MIN_SEP[ds])) & (a >= Z_DETECT) & valid[k]
        pk[:BORDER] = False
        pk[-BORDER:] = False
        pk[:, :BORDER] = False
        pk[:, -BORDER:] = False
        for y, x in np.argwhere(pk):
            pts.append([y, x, k, a[y, x]])
    pts = np.array(pts, float)
    order = np.argsort(-pts[:, 3])
    centers = []
    members = []
    for i in order:
        p = pts[i]
        hit = -1
        for c in range(len(centers)):
            if np.hypot(p[0] - centers[c][0], p[1] - centers[c][1]) <= CLUSTER_R[ds]:
                hit = c
                break
        if hit < 0:
            centers.append([p[0], p[1]])
            members.append([i])
        else:
            members[hit].append(i)
    # merge clusters closer than MERGE_R (keep the stronger one's position)
    for a_ in range(len(centers)):
        for b_ in range(a_ + 1, len(centers)):
            if members[b_] and members[a_] and np.hypot(centers[a_][0] - centers[b_][0], centers[a_][1] - centers[b_][1]) <= MERGE_R[ds]:
                members[a_] += members[b_]
                members[b_] = []
    defects = []
    for c in range(len(centers)):
        if not members[c]:
            continue
        frames = np.unique(pts[members[c], 2])
        if len(frames) >= MIN_FRAMES:
            w = pts[members[c], 3]
            cy = float(np.average(pts[members[c], 0], weights=w))
            cx = float(np.average(pts[members[c], 1], weights=w))
            defects.append(dict(y=cy, x=cx, n_frames_detected=int(len(frames))))

    # --- I-V per defect: disk vs row-matched annulus, 2 scans x (trace, retrace) per bias ---
    rows_out = []
    for d_i in range(len(defects)):
        d = defects[d_i]
        r = np.hypot(yy - d["y"], xx - d["x"])
        disk = r <= R_DEF[ds]
        ring = (r >= R_BG[ds][0]) & (r <= R_BG[ds][1])
        for o in defects:
            if o is not d:
                ring &= np.hypot(yy - o["y"], xx - o["x"]) > R_BG[ds][0]
        drows = np.unique(np.argwhere(disk)[:, 0])
        per_frame = []
        for k in range(n):
            vals_def = []
            vals_bg = []
            contrasts = []
            noise = []
            for img in [cur[k], cur_r[k]]:
                m_ok = valid[k]
                dd = disk & m_ok
                rr = ring & m_ok
                if dd.sum() < 5 or rr.sum() < 20:
                    continue
                # row-matched contrast removes line-to-line current jumps
                cs = []
                for y in drows:
                    rowd = dd[y]
                    rowb = rr[y]
                    if rowd.sum() and rowb.sum() >= 3:
                        cs.append(img[y][rowd].mean() - np.median(img[y][rowb]))
                if not cs:
                    continue
                contrasts.append(float(np.mean(cs)))
                vals_def.append(float(img[dd].mean()))
                vals_bg.append(float(np.median(img[rr])))
                noise.append(float(1.4826 * np.median(np.abs(img[rr] - np.median(img[rr])))))
            per_frame.append(dict(k=k, contrast=contrasts, i_def=vals_def, i_bg=vals_bg, noise=noise))
        # combine the two scans at each bias (and trace/retrace)
        vb = np.unique(bias)
        iv = []
        for v in vb:
            ks = np.flatnonzero(bias == v)
            c = sum([per_frame[k]["contrast"] for k in ks], [])
            idf = sum([per_frame[k]["i_def"] for k in ks], [])
            ibg = sum([per_frame[k]["i_bg"] for k in ks], [])
            nz = sum([per_frame[k]["noise"] for k in ks], [])
            tracked = bool(measured[ks].any())
            if len(c) < 2:
                iv.append(dict(v=float(v), ok=False))
                continue
            c = np.array(c)
            sem = c.std(ddof=1) / np.sqrt(len(c))
            # floor the repeat error by the pixel noise averaged over the disk
            sem = max(sem, np.median(nz) / np.sqrt(disk.sum()))
            t = float(c.mean() / sem)
            iv.append(dict(v=float(v), ok=True, i_def=float(np.mean(idf)), i_bg=float(np.mean(ibg)),
                           contrast=float(c.mean()), contrast_sem=float(sem), t=t,
                           cnr=float(abs(c.mean()) / max(np.median(nz), 1e-9)),
                           distinguishable=bool(abs(t) >= T_DISTINCT), tracked=tracked, n=int(len(c))))
        # dI/dV of defect and background (smoothed derivative over bias)
        okv = [p for p in iv if p["ok"]]
        if len(okv) >= SG_WIN:
            V = np.array([p["v"] for p in okv])
            Id = np.array([p["i_def"] for p in okv])
            Ib = np.array([p["i_bg"] for p in okv])
            dv = np.median(np.diff(V))
            gd = savgol_filter(Id, SG_WIN, 2, deriv=1, delta=dv)
            gb = savgol_filter(Ib, SG_WIN, 2, deriv=1, delta=dv)
            for j in range(len(okv)):
                okv[j]["didv_def"] = float(gd[j])
                okv[j]["didv_bg"] = float(gb[j])
        n_sig = sum(1 for p in iv if p["ok"] and p["distinguishable"])
        if n_sig < MIN_SIGNIF:
            continue
        rows_out.append(dict(defect=len(rows_out), n_significant_biases=n_sig, y=d["y"], x=d["x"], y_nm=d["y"] * px_nm, x_nm=d["x"] * px_nm,
                             n_frames_detected=d["n_frames_detected"], iv=iv))
    json.dump(dict(dataset=ds, px_nm=px_nm, defects=rows_out), open(OUT % ds, "w"), indent=1)
    print("dataset", ds, "defects", len(rows_out))
    for d in rows_out:
        ok = [p for p in d["iv"] if p["ok"]]
        nd = [p["v"] for p in ok if not p["distinguishable"]]
        print("  defect %d at (%.1f, %.1f) nm, seen in %d frames; indistinguishable at %d of %d biases: %s" % (
            d["defect"], d["x_nm"], d["y_nm"], d["n_frames_detected"], len(nd), len(ok),
            "%+.1f..%+.1f V" % (min(nd), max(nd)) if nd else "-"))
