"""Which blob measurement tracks the true size of small isolated particles best? (tile 0 of the full run, seed 204)"""
import sys, json, math
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage import measure, morphology
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import load, RUN, LAB
S = load(RUN + "try2/skill.py")
D = np.load(LAB + "l4e1_seed204.npz")
res = json.load(open(LAB + "l4e1_seed204.json"))["res"]
tr = D["truth"]
Gn1, *_ = S._frame_matrix(np.array(res["G_matrix_tile_mag"]))
Ginv = np.linalg.inv(Gn1)
pose = np.array(res["tile_poses_nm"][0])
a = D["img1"].astype(float)
px = 2.70465353
lit = S._lit_mask(a)
r = np.where(lit, S._prep(a), 0.0)
c0 = 1023.5
# truth in tile pixels
q = (tr[:, :2] - pose) @ Gn1.T
tcol, trow = q[:, 0] / px + c0, q[:, 1] / px + c0
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
iso = np.ones(len(tr), bool)
for i in np.where(inner)[0]:
    d = np.hypot(tcol - tcol[i], trow - trow[i]) * px
    iso[i] = ((d < 70) & inner).sum() == 1
sel = np.where(inner & iso & (tr[:, 3] <= 1.6) & (tr[:, 2] >= 5) & (tr[:, 2] <= 40))[0]
print("isolated round truth in tile", len(sel))
for sm in (1.0, 1.5):
    g = ndi.gaussian_filter(r, sm)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    print("sm", sm, "sigma", sg)
    feats = []
    for i in sel:
        cy, cx = trow[i], tcol[i]
        y0, y1, x0, x1 = int(cy) - 30, int(cy) + 31, int(cx) - 30, int(cx) + 31
        win = g[y0:y1, x0:x1] / sg
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(yy - cy, xx - cx)
        f = {}
        for thr in (3, 5, 8, 12):
            m_ = win < -thr
            m_ = ndi.binary_closing(m_, structure=morphology.disk(2)) if thr == 3 else m_
            lab, n = ndi.label(m_)
            # component nearest the centre within 12 px
            best, bd = 0, 1e9
            for l in range(1, n + 1):
                ys, xs = np.where(lab == l)
                dmin = np.min(np.hypot(ys + y0 - cy, xs + x0 - cx))
                if dmin < bd:
                    bd, best = dmin, l
            if best == 0 or bd > 8:
                f["A%d" % thr] = 0.0
            else:
                f["A%d" % thr] = float((lab == best).sum()) * px * px
        within = rr < 9
        dark = np.clip(-win, 0, None)
        f["flux9"] = float(dark[within].sum()) * px * px
        f["min"] = float(win.min())
        f["flux15"] = float(dark[rr < 15].sum()) * px * px
        # radial profile: radius where mean darkness over annulus drops below 2 sigma
        prof = [dark[(rr >= k) & (rr < k + 1)].mean() for k in range(0, 20)]
        f["prof_r"] = next((k for k, p in enumerate(prof) if p < 2.0), 20)
        feats.append(f)
    d_true = tr[sel, 2]
    for name in feats[0]:
        v = np.array([f[name] for f in feats])
        m1 = (d_true >= 5) & (d_true <= 20)
        rho = spearmanr(v[m1], d_true[m1])[0]
        # separability of 8-10 vs 10-13 true
        s1 = (d_true >= 7) & (d_true < 10)
        s2 = (d_true >= 10) & (d_true < 14)
        if s1.sum() > 3 and s2.sum() > 3:
            # AUC
            x1, x2 = v[s1], v[s2]
            auc = np.mean([(a_ < b_) + 0.5 * (a_ == b_) for a_ in x1 for b_ in x2])
        else:
            auc = float("nan")
        # 25-30 vs 30-40
        s3 = (d_true >= 22) & (d_true < 30)
        s4 = (d_true >= 30) & (d_true < 40)
        x3, x4 = v[s3], v[s4]
        auc2 = np.mean([(a_ < b_) + 0.5 * (a_ == b_) for a_ in x3 for b_ in x4]) if s3.sum() > 3 and s4.sum() > 3 else float("nan")
        print("  %-8s spearman(5-20nm) %.2f  AUC 7-10 vs 10-14: %.2f (n %d/%d)  AUC 22-30 vs 30-40: %.2f" % (name, rho, auc, s1.sum(), s2.sum(), auc2))
