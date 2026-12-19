"""Through-focus: visibility of wanted compact particles by band-pass energy and by darkness, per defocus."""
import importlib.util, pickle, sys
import numpy as np
from scipy import ndimage as ndi
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "y3_focus_%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
I2S = np.array([[0.1086, 0.9941], [0.9941, -0.1086]])
inv = np.linalg.inv(I2S)
want = [p for p in d["particles"] if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
allp = d["particles"]
for r in d["rec"]:
    a = r["data"].astype(float)
    pix = r["pix"]
    n = a.shape[0]
    c = mod._flat(a, pix)
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
    E = bp ** 2
    res = {}
    for se in (2.0, 3.5):
        S = ndi.gaussian_filter(E, se)
        z = (S - np.median(S)) / (1.4826 * np.median(np.abs(S - np.median(S))))
        sm = ndi.gaussian_filter(c, se)
        zd = (np.median(sm) - sm) / (1.4826 * np.median(np.abs(sm - np.median(sm))))
        zs, zds = [], []
        for p in want:
            pos = np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]])
            q = inv @ pos / pix + (n - 1) / 2.0
            if q.min() < 15 or q.max() > n - 16:
                continue
            x0, y0 = int(round(q[0])), int(round(q[1]))
            rr = 3
            zs.append(z[y0 - rr:y0 + rr + 1, x0 - rr:x0 + rr + 1].max())
            zds.append(zd[y0 - rr:y0 + rr + 1, x0 - rr:x0 + rr + 1].max())
        zs, zds = np.array(zs), np.array(zds)
        # background: fraction of pixels of the tile above threshold
        res[se] = (len(zs), [float((zs > t).mean()) for t in (3, 5, 8)], [float((z > t).mean()) for t in (3, 5, 8)],
                   [float((zds > t).mean()) for t in (4, 6)], [float((zd > t).mean()) for t in (4, 6)])
    print("defocus %7.1f  noise MAD %.4f" % (r["true_defocus"], 1.4826 * np.median(np.abs(c - np.median(c)))))
    for se, v in res.items():
        print("   se %.1f  n_want %d  energy z>3/5/8 frac wanted %s | frac all pixels %s || dark z>4/6 wanted %s | pixels %s" % (
            se, v[0], np.round(v[1], 2), np.round(v[2], 3), np.round(v[3], 2), np.round(v[4], 3)))
