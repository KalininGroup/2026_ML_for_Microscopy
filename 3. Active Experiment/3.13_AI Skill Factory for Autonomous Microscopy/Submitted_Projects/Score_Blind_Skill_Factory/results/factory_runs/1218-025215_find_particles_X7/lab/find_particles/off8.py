import importlib.util, math
import numpy as np
from skimage import feature, transform
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d4 = np.load(LAB + "exp4_seed83.npz")
d5 = np.load(LAB + "exp5_seed83.npz")
px0, pxw = 5.87206793, 2.09005593
step = 750.0
mm = np.array([np.array([-11.2155, -103.8407]) / step, np.array([-93.19, 6.28]) / step]).T
u, sv, vt = np.linalg.svd(mm)
orth = u @ vt
unit_a = -orth.T
print("orth", orth, "scale", sv * px0)
# truth: skill-frame link centre = p0 + (-2.2, -1.6)  (true xmag offset from the twin's own centre readout)


def run(r0raw, lkraw, coarse, label, lk_smooth=True):
    r0 = mod._reg_image(r0raw)
    lk = mod._reg_image(lkraw)
    r0c = transform.rescale(r0, px0 / coarse, order=1, anti_aliasing=True) if px0 < coarse else (transform.rescale(r0, px0 / coarse, order=1, anti_aliasing=True) if px0 > coarse else r0)
    lkc = transform.rescale(lk, pxw / coarse, order=1, anti_aliasing=True) if pxw != coarse else lk
    a_c = unit_a * coarse
    big, small = (r0c, lkc) if r0c.shape[0] >= lkc.shape[0] else (lkc, r0c)
    small_is_link = r0c.shape[0] >= lkc.shape[0]
    cc = feature.match_template(big, small)
    pr, pc = np.unravel_index(int(np.argmax(cc)), cc.shape)
    rr, cc_col = mod._subpixel_peak(cc)
    t_small = np.array([cc_col + 0.5 * (small.shape[1] - 1), rr + 0.5 * (small.shape[0] - 1)])
    c_big = np.array([0.5 * (big.shape[1] - 1), 0.5 * (big.shape[0] - 1)])
    off = a_c @ (t_small - c_big) if small_is_link else -a_c @ (t_small - c_big)
    print(label, "coarse", coarse, "shapes", big.shape, small.shape, "peak", cc.max(), "offset nm", off)


for k in ("t04", "t16"):
    run(d4["r0"], d5[k], 5.872, "coarse=5.87 " + k)
    run(d4["r0"], d5[k], 4.0, "coarse=4.0 " + k)
    run(d4["r0"], d5[k], 2.09, "coarse=2.09 " + k)
# use 1024 frame at start mag (b0, 2.936 px) as reference
run(d4["b0"], d5["t16"], 2.936, "b0 ref coarse=2.936 t16")
run(d4["b0"], d5["t16"], 4.0, "b0 ref coarse=4.0 t16")
print("expected true offset about (-2.2, -1.6) nm")
