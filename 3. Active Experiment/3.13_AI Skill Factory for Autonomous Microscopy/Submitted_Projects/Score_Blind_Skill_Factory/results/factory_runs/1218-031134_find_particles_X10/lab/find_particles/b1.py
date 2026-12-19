"""b1: per-object features of the outline detector on ONE tile (the start view) vs ground truth (development only).
Seeds: 302 (10-30 rods, 2048px), 66 (20-60 rods), 413 (40-120 compact), 270 (20-60 compact).
Saves a pickle of rows: seed, feature dict, label (matched to a wanted particle / matches any particle / none)."""
import sys, math, pickle, importlib.util
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-031134_find_particles_X10/loop4/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", SK)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

sk = bench()
import mlm3.skills as _msk
from tem_twin3 import multiscale as ms
rows = []
seeds = [int(a) for a in sys.argv[1:]] or [302, 66]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        lo, hi = params["size_nm"]; amin, amax = params["aspect"]
        print("seed", seed, params, flush=True)
        inten0 = m.optics.intensity
        foc0 = float(m.optics.focusing.tem.defocus)
        m.optics.intensity = inten0 + 0.12
        a, p256 = S._grab(m, 256, 0.1)
        rate = float(np.median(a[100:156, 100:156])) / (0.1 * p256 * p256)
        _, p512 = S._grab(m, 512, 0.05)
        p1024 = p512 * 0.5
        n_px = 2048 if lo < 20 else 1024
        pix = p1024 * 1024.0 / n_px
        texp = float(np.clip((S.TARGET_COUNTS_3NM / 9.0) / rate, 0.3, 8.0))
        res = S._focus_scan(m, m.optics.focusing.tem, foc0, max(0.3, texp / 3.0))
        print("focus", {k: v for k, v in res.items() if k.startswith("focus_")}, flush=True)
        img, pp = S._grab(m, n_px, texp)
        pix = pp
        m.optics.intensity = inten0
        m.optics.focusing.tem.defocus = foc0
        # ground truth in the start frame
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = ms.build("MgO_Au_ZnO_powder").truth(cx - 3000, cy - 3000, cx + 3000, cy + 3000).get("particles") or []
        M = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])   # image_to_stage (measured by the skill on the twin)
        centre = (n_px - 1) / 2.0
        # truth particles inside the tile (relative to centre, stage nm)
        T = []
        for p in allp:
            T.append((p["x_nm"] - cx, p["y_nm"] - cy, p["equivalent_diameter_nm"], _msk._aspect(p)))
        T = np.array(T)
        wanted = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= amin) & (T[:, 3] <= amax)
        # detect with the skill's outline detector, with extra features
        c = S._flat(img, pix)
        g = ndi.gaussian_filter(c, S.OUTLINE_SMOOTH_PX)
        sig = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
        from skimage.measure import label, regionprops
        mask = g < -S.OUTLINE_K * sig
        mask2 = ndi.binary_closing(mask, structure=np.ones((3, 3)))
        filled = ndi.binary_fill_holes(mask2)
        lab = label(filled)
        n_found = 0
        for r in regionprops(lab):
            if r.area < 6:
                continue
            r0, c0, r1, c1 = r.bbox
            if min(r0, c0, n_px - r1, n_px - c1) <= 1:
                continue
            cy_, cx_ = r.centroid
            o = {"x": cx_, "y": cy_, "area": float(r.area), "major": float(r.axis_major_length),
                 "minor": float(r.axis_minor_length), "edge": 5.0}
            eqd, asp = S._size_outline(o, pix)
            rr = lab[r0:r1, c0:c1] == r.label
            gv = g[r0:r1, c0:c1][rr]
            fr = (mask[r0:r1, c0:c1] & rr)
            pos = pix * (M @ np.array([cx_ - centre, cy_ - centre]))
            d = np.hypot(T[:, 0] - pos[0], T[:, 1] - pos[1])
            tol = 0.5 * T[:, 2] + 5
            ok = d <= tol
            lab_w = bool((ok & wanted).any())
            lab_any = bool(ok.any())
            rows.append(dict(seed=seed, lo=lo, hi=hi, amin=amin, amax=amax, pix=pix, eqd=eqd, asp=asp, area=o["area"],
                             major=o["major"] * pix, minor=o["minor"] * pix, depth=float(-gv.min() / sig),
                             mean_g=float(-gv.mean() / sig), fringe_n=int(fr.sum()), fringe_frac=float(fr.sum() / rr.sum()),
                             p10=float(-np.percentile(gv, 10) / sig),
                             solidity=float(r.solidity), wanted=lab_w, anyp=lab_any, pos=pos))
        # recall breakdown: for each wanted truth particle inside the tile, nearest detection
        half = pix * n_px / 2.0
        inside = (np.abs(T[:, 0]) < half - 40) & (np.abs(T[:, 1]) < half - 40)
        # (box is in stage coordinates; tile is rotated 6 deg, so the inside test is approximate)
        print("seed", seed, "wanted in tile (approx)", int((wanted & inside).sum()), "all particles", int(inside.sum()), flush=True)
        miss = []
        for i in np.where(wanted & inside)[0]:
            q = np.linalg.solve(M, T[i, :2]) / pix + centre
            miss.append((float(T[i, 2]), float(T[i, 3]), float(q[0]), float(q[1])))
        pickle.dump(dict(rows=rows, miss=miss), open("<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/b1_rows.pkl", "wb"))
        np.save("<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/b1_img_%d.npy" % seed, img.astype(np.float32))
        pickle.dump(dict(T=T, wanted=wanted, M=M, centre=centre, pix=pix, n_px=n_px, params=params), open("<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/b1_truth_%d.pkl" % seed, "wb"))
print("done")
