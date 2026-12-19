import json, sys, importlib.util, math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk_t", "results/factory_runs/1218-025215_find_particles_X7/loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = json.load(open(LAB + "exp61_s%d.json" % seed))
tiles = np.load(LAB + "exp61_s%d_tiles.npy" % seed)
K = {k: i for i, k in enumerate(d["keys"])}
C = np.array(d["cands"]); T = np.array(d["truth"])
orth = np.array(d["info"]["axes_matrix"]); px = d["info"]["px_nm"]
a_w = -orth.T * px
q = np.stack([C[:, K["col"]] - 511.5, C[:, K["row"]] - 511.5], 1)
cc = np.array([C[i, [K["x"], K["y"]]] - a_w @ q[i] for i in range(len(C))])
cen = np.array([504.5, 1592.2])
inti = np.where(np.hypot(cc[:, 0] - cen[0], cc[:, 1] - cen[1]) < 3.0)[0]
print("tile0 cands", len(inti))
img = tiles[0]
c = mod._flat(img)
cs = ndi.gaussian_filter(c, 1.0)
sig = 1.4826 * np.median(np.abs(cs - np.median(cs)))
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
rows = []
for i in inti:
    col, row = C[i, K["col"]], C[i, K["row"]]
    if C[i, K["edge"]] > 0 or C[i, K["weak"]] > 0:
        continue
    xy = C[i, [K["x"], K["y"]]]
    dist = np.hypot(T[:, 0] - xy[0], T[:, 1] - xy[1])
    j = int(np.argmin(dist))
    t = T[j]
    near = dist[j] <= 0.5 * t[2] + 5
    wanted = near and lo <= t[2] <= hi and alo <= t[3] <= ahi
    r0, c0 = int(round(row)), int(round(col))
    W = 40
    a0, b0 = r0 - W, c0 - W
    if a0 < 0 or b0 < 0 or r0 + W + 1 > 1024 or c0 + W + 1 > 1024:
        continue
    win = cs[a0:r0 + W + 1, b0:c0 + W + 1]
    out = []
    for k in (2.0, 2.5, 3.5):
        m_ = np.abs(win) > k * sig
        m_ = ndi.binary_closing(m_, structure=np.ones((3, 3)), iterations=1)
        m_ = ndi.binary_fill_holes(m_)
        lab, _ = ndi.label(m_)
        l0 = lab[W, W]
        if l0 == 0:
            # nearest labelled pixel within 3 px
            sub = lab[W - 3:W + 4, W - 3:W + 4]
            vals = sub[sub > 0]
            l0 = np.bincount(vals).argmax() if len(vals) else 0
        if l0 == 0:
            out.append((np.nan, np.nan)); continue
        reg = lab == l0
        rp = measure.regionprops(reg.astype(int))[0]
        out.append((2 * math.sqrt(rp.area / math.pi) * px, rp.axis_major_length / max(rp.axis_minor_length, 1)))
    plateau = cs[max(r0 - 1, 0):r0 + 2, max(c0 - 1, 0):c0 + 2].mean() / sig
    rows.append([t[2], t[3], float(near), float(wanted), C[i, K["eq"]], C[i, K["aspect"]], C[i, K["z"]], plateau] + [v for o in out for v in o])
R = np.array(rows)
print("n", len(R), "near a true particle", int(R[:, 2].sum()), "wanted", int(R[:, 3].sum()))
nr = R[R[:, 2] > 0]
names = ["edge", "ext2.0", "ext2.5", "ext3.5"]
est = {"edge": nr[:, 4], "ext2.0": nr[:, 8], "ext2.5": nr[:, 10], "ext3.5": nr[:, 12]}
for kn in names:
    e = est[kn]
    ok = np.isfinite(e)
    ratio = e[ok] / nr[ok, 0]
    print("%-7s ratio est/true(eq): median %.2f IQR %.2f..%.2f ; |log ratio| median %.2f" % (kn, np.median(ratio), np.percentile(ratio, 25), np.percentile(ratio, 75), np.median(np.abs(np.log(ratio)))))
# selection quality per estimator (size window only, +aspect from candidate)
nw = R[:, 3].sum()
tot_w = 152
for kn, col_ in (("edge", 4), ("ext2.0", 8), ("ext2.5", 10), ("ext3.5", 12)):
    for vf in (1.0, 1.1, 1.2):
        e = R[:, col_] * (1.0 if kn == "edge" else vf)
        sel = np.isfinite(e) & (e >= lo) & (e <= hi)
        tp = int((sel & (R[:, 3] > 0)).sum())
        fp = int(sel.sum() - tp)
        pr = tp / max(sel.sum(), 1)
        rc = tp / tot_w
        print("%-7s vf %.1f selected %d tp %d fp %d precision %.2f recall(vs 152) %.2f F1 %.2f" % (kn, vf, sel.sum(), tp, fp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
        if kn == "edge":
            break
# aspect from extent
for kn, col_ in (("ext2.5", 11),):
    a = R[:, col_]
    print("aspect ext2.5 of wanted: median %.2f p90 %.2f ; edge-aspect median %.2f p90 %.2f" % (np.nanmedian(a[R[:, 3] > 0]), np.nanpercentile(a[R[:, 3] > 0], 90), np.median(R[R[:, 3] > 0, 5]), np.percentile(R[R[:, 3] > 0, 5], 90)))
