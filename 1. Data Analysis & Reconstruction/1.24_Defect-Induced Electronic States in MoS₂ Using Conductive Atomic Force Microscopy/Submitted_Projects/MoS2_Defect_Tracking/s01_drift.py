import json
import os
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, maximum_filter, shift as nd_shift

# --- settings ---
DATASETS = [1, 2, 3, 4]
DATA = "data/Dataset_%d.npz"
OUT = "work/aligned_%d.npz"
BG_SIGMA = {1: 10.0, 2: 10.0, 3: 40.0, 4: 40.0}  # local-background scale (px)
SMOOTH = {1: 2.0, 2: 2.0, 3: 10.0, 4: 10.0}   # blob scale: 86 nm vs 10 nm frames (defect ~3 nm wide)
OUTLIER = {1: 6.0, 2: 6.0, 3: 25.0, 4: 25.0}   # px: a shift must agree with its neighbours in time
Z_DETECT = 6.0         # |z| peak needed to call a blob in one frame
MIN_SEP = {1: 15, 2: 15, 3: 60, 4: 60}   # px between blobs in one frame
INLIER = 8.0           # px: a blob matches a reference defect if this close after the shift
MAX_JUMP = 90.0        # px: largest drift considered
BORDER = 6

os.makedirs("work", exist_ok=True)
os.makedirs("results", exist_ok=True)
summary = {}
for ds in DATASETS:
    z = np.load(DATA % ds)
    meta = json.loads(str(z["meta"]))
    # Igor stores (fast, slow): transpose so rows are scan lines
    cur = np.transpose(z["current_trace"], (0, 2, 1)) * 1e12
    cur_r = np.transpose(z["current_retrace"], (0, 2, 1)) * 1e12
    n = cur.shape[0]
    H = cur.shape[1]
    bias = np.array([float(m["SurfaceVoltage"]) for m in meta])
    size_nm = float(meta[0]["ScanSize"]) * 1e9

    # --- signed contrast map per frame: line-levelled, local background removed, noise units ---
    zmaps = np.empty(cur.shape, np.float32)
    for k in range(n):
        lv = cur[k] - np.median(cur[k], axis=1, keepdims=True)
        dev = lv - gaussian_filter(lv, BG_SIGMA[ds])
        mad = 1.4826 * np.median(np.abs(dev - np.median(dev))) + 1e-12
        zmaps[k] = gaussian_filter(dev / mad, SMOOTH[ds]) * np.sqrt(4 * np.pi) * SMOOTH[ds]

    # --- blob detections per frame (either sign) ---
    dets = []
    for k in range(n):
        a = np.abs(zmaps[k])
        pk = (a == maximum_filter(a, size=MIN_SEP[ds])) & (a >= Z_DETECT)
        pk[:BORDER] = False
        pk[-BORDER:] = False
        pk[:, :BORDER] = False
        pk[:, -BORDER:] = False
        yx = np.argwhere(pk).astype(float)
        if len(yx):
            dets.append(np.column_stack([yx, a[pk]]))
        else:
            dets.append(np.zeros((0, 3)))

    # --- reference defects: blobs of the frame with the strongest detections ---
    strength = np.zeros(n)
    for k in range(n):
        if len(dets[k]):
            strength[k] = np.sort(dets[k][:, 2])[::-1][:3].sum()
    k_ref = int(np.argmax(strength))
    top = dets[k_ref]
    ref = top[top[:, 2] >= 0.5 * top[:, 2].max()][:, :2]

    # --- per frame: translation that puts the most blobs on reference defects ---
    shift = np.full((n, 2), np.nan)
    n_in = np.zeros(n, int)
    for k in range(n):
        d = dets[k][:, :2]
        best = None
        for i in range(len(d)):
            for j in range(len(ref)):
                s = ref[j] - d[i]
                if np.hypot(*s) > MAX_JUMP:
                    continue
                moved = d + s
                dist = np.hypot(moved[:, None, 0] - ref[None, :, 0], moved[:, None, 1] - ref[None, :, 1])
                m = dist.min(axis=1) <= INLIER
                pairs = dist.argmin(axis=1)[m]
                s2 = np.mean(ref[pairs] - d[m], axis=0)
                score = (int(m.sum()), -float(np.hypot(*s2)))
                if best is None or score > best[0]:
                    best = (score, s2)
        if best is not None:
            shift[k] = best[1]
            n_in[k] = best[0][0]

    # --- trust multi-defect matches; accept single-blob ones only if they agree with neighbours ---
    good = np.isfinite(shift[:, 0]) & (n_in >= min(2, len(ref)))
    idx = np.arange(n)
    if good.sum() >= 2:
        for k in np.flatnonzero(np.isfinite(shift[:, 0]) & ~good):
            guess = np.array([np.interp(k, idx[good], shift[good, 0]), np.interp(k, idx[good], shift[good, 1])])
            if np.hypot(*(shift[k] - guess)) <= 2 * INLIER:
                good[k] = True
    # --- reject shifts that disagree with the median of their measured neighbours ---
    for it in range(3):
        gi = np.flatnonzero(good)
        bad = []
        for j in range(len(gi)):
            nb = gi[max(0, j - 3):j + 4]
            nb = nb[nb != gi[j]]
            if len(nb) >= 2:
                med = np.median(shift[nb], axis=0)
                if np.hypot(*(shift[gi[j]] - med)) > OUTLIER[ds]:
                    bad.append(gi[j])
        good[bad] = False
    if good.sum() == 0:
        good[k_ref] = True
        shift[k_ref] = 0.0
    final = np.column_stack([np.interp(idx, idx[good], shift[good, 0]),
                             np.interp(idx, idx[good], shift[good, 1])])

    # --- apply: aligned maps in the reference frame's coordinates ---
    cur_a = np.empty_like(cur)
    cur_ra = np.empty_like(cur)
    z_a = np.empty_like(zmaps)
    valid = np.empty(cur.shape, bool)
    for k in range(n):
        cur_a[k] = nd_shift(cur[k], final[k], order=1, mode="nearest")
        cur_ra[k] = nd_shift(cur_r[k], final[k], order=1, mode="nearest")
        z_a[k] = nd_shift(zmaps[k], final[k], order=1, mode="nearest")
        valid[k] = nd_shift(np.ones((H, H)), final[k], order=0, mode="constant", cval=0) > 0.5

    np.savez_compressed(OUT % ds, cur=cur_a.astype(np.float32), cur_r=cur_ra.astype(np.float32),
                        z=z_a, valid=valid, bias=bias, shift=final, measured=good,
                        ref=ref, k_ref=k_ref, size_nm=size_nm,
                        files=np.array([m["file"] for m in meta]),
                        scan_down=np.array([int(m["ScanDown"]) for m in meta]))
    px_nm = size_nm / H
    summary[ds] = dict(size_nm=size_nm, n_ref_defects=int(len(ref)), ref_frame=k_ref,
                       ref_bias=float(bias[k_ref]), frames_with_measured_shift=int(good.sum()),
                       drift_range_nm=(np.ptp(final, axis=0) * px_nm).round(2).tolist(),
                       first_to_last_nm=round(float(np.hypot(*(final[-1] - final[0])) * px_nm), 2))
    print(ds, summary[ds], flush=True)
json.dump(summary, open("results/drift_summary.json", "w"), indent=1)
