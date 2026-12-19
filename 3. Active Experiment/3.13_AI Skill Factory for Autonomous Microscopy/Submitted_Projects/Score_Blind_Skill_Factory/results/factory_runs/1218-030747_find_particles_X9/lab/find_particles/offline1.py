import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
from skimage import io as skio
from factory.twin import bench
import warnings
warnings.filterwarnings("ignore")

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed, size = int(sys.argv[1]), int(sys.argv[2])
meta = json.load(open(LAB + "meta_s%d.json" % seed))
px = 3006.5 / size
tiles = {k: np.load(LAB + "tile_s%d_%d_%s.npy" % (seed, size, k)) for k in "cen"}
regs = {k: mod._prep_reg(v, px) for k, v in tiles.items()}
for k in "en":
    sh, z = mod._register(regs[k], regs["c"])
    print("shift c->%s" % k, sh, "z", z)
sh_e, z_e = mod._register(regs["e"], regs["c"])
sh_n, z_n = mod._register(regs["n"], regs["c"])

# noise and contrast
d = tiles["c"]
sm = ndi.gaussian_filter(d, 1.5)
print("rel std of raw", d.std() / d.mean(), "of smoothed", sm.std() / sm.mean())
hp = d / ndi.gaussian_filter(d, 30) - 1
hps = ndi.gaussian_filter(hp, 1.2)
print("hp std", hp.std(), "hps std", hps.std(), "MAD sigma", 1.4826 * np.median(np.abs(hps - np.median(hps))), "min", hps.min(), "p0.1", np.percentile(hps, 0.1))
img = np.clip((hps + 0.03) / 0.06, 0, 1)
skio.imsave(LAB + "off1_c_s%d.png" % seed, (img * 255).astype(np.uint8), check_contrast=False)
# truth overlay in the pixel frame given A estimated from shifts
M = np.array([np.array(sh_e) / 1984.0, np.array(sh_n) / 1984.0]).T
Aneg, S = mod._polar(M)
A = -Aneg
print("A", A, "S", S)
ox, oy = meta["truth"]["offset_nm"]
cx, cy = meta["x0"] + ox, meta["y0"] + oy
ps = sk._particles("MgO_Au_ZnO_powder", cx - 1500, cy - 1500, cx + 1500, cy + 1500)
print("truth in tile", len(ps))
rgb = np.stack([img] * 3, -1)
n = size
for p in ps:
    P = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
    dv = A @ P                                   # image displacement (nm) col,row
    c = dv[0] / px + (n - 1) / 2
    r = dv[1] / px + (n - 1) / 2
    rad = max(3, p["equivalent_diameter_nm"] / px / 2 + 3)
    col = (0, 1, 0) if (meta["params"]["size_nm"][0] <= p["equivalent_diameter_nm"] <= meta["params"]["size_nm"][1]) else (1, 0, 0)
    t = np.linspace(0, 2 * np.pi, 40)
    for a in t:
        rr, cc = int(round(r + rad * math.sin(a))), int(round(c + rad * math.cos(a)))
        if 0 <= rr < n and 0 <= cc < n:
            rgb[rr, cc] = col
sub = rgb[:512, :512]
skio.imsave(LAB + "off1_c_s%d_truth_crop.png" % seed, (np.kron(sub, np.ones((2, 2, 1))) * 255).astype(np.uint8), check_contrast=False)
print("saved")
# contrast of truth particles at their pixel positions
rows = []
for p in ps:
    P = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
    dv = A @ P
    c = int(round(dv[0] / px + (n - 1) / 2)); r = int(round(dv[1] / px + (n - 1) / 2))
    if 5 <= r < n - 5 and 5 <= c < n - 5:
        rows.append((p["shape"], p["equivalent_diameter_nm"], hps[r - 2:r + 3, c - 2:c + 3].min()))
for shp in ("sphere", "cube", "rod"):
    v = [(dq, mn) for s_, dq, mn in rows if s_ == shp]
    if v:
        v = np.array(v)
        for lo_, hi_ in ((0, 10), (10, 20), (20, 40), (40, 200)):
            sel = v[(v[:, 0] >= lo_) & (v[:, 0] < hi_)]
            if len(sel):
                print(shp, "d_eq %d-%d" % (lo_, hi_), "n", len(sel), "median local min contrast %.4f" % np.median(sel[:, 1]), "frac below -0.012: %.2f" % np.mean(sel[:, 1] < -0.012))
