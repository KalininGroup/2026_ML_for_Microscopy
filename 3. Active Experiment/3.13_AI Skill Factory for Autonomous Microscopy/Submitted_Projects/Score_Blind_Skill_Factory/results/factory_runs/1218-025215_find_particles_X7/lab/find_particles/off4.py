import importlib.util, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def xcorr_shift(a, b, max_shift=None):
    """Content at q in a appears at q + d in b. Returns (d (col,row), rho, z)."""
    w = mod._window(a.shape)
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    cc = np.fft.irfft2(np.conj(fa) * fb, s=a.shape)
    cc = cc / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12)
    h, wd = cc.shape
    ccs = np.fft.fftshift(cc)                                  # lag 0 at (h//2, wd//2)
    lim_r = int(max_shift if max_shift else h // 3)
    lim_c = int(max_shift if max_shift else wd // 3)
    sub = ccs[h // 2 - lim_r:h // 2 + lim_r + 1, wd // 2 - lim_c:wd // 2 + lim_c + 1]
    r, c = np.unravel_index(int(np.argmax(sub)), sub.shape)
    peak = float(sub[r, c])
    mask = np.ones(sub.shape, dtype=bool)
    mask[max(r - 6, 0):r + 7, max(c - 6, 0):c + 7] = False
    bg = sub[mask]
    z = (peak - float(bg.mean())) / (float(bg.std()) + 1e-12)
    dr = dc = 0.0
    if 0 < r < sub.shape[0] - 1:
        p, q, s = sub[r - 1, c], sub[r, c], sub[r + 1, c]
        den = p - 2 * q + s
        dr = 0.5 * (p - s) / den if abs(den) > 1e-12 else 0.0
    if 0 < c < sub.shape[1] - 1:
        p, q, s = sub[r, c - 1], sub[r, c], sub[r, c + 1]
        den = p - 2 * q + s
        dc = 0.5 * (p - s) / den if abs(den) > 1e-12 else 0.0
    return np.array([c - lim_c + dc, r - lim_r + dr]), peak, z


# sign test
rng = np.random.default_rng(0)
base = ndi.gaussian_filter(rng.normal(size=(300, 300)), 3)
A = base[50:250, 50:250]
B = base[47:247, 52:252]          # feature (r,c) in A at (r+3, c-2) in B -> d = (col -2, row +3)
print("synthetic", xcorr_shift(A, B))
d = np.load(LAB + "exp4_seed83.npz")
for k1, k2 in [("r0", "r1x"), ("r0", "r1y"), ("b0", "b1x"), ("r1x", "r1y")]:
    a, b = mod._reg_image(d[k1]), mod._reg_image(d[k2])
    print(k1, k2, xcorr_shift(a, b))
# a wrong pair (no true overlap -> noise): shuffled
a = mod._reg_image(d["r0"])
b = np.roll(mod._reg_image(d["r1x"]), 0, 0)[::-1, :].copy()
print("flipped (should be low z)", xcorr_shift(a, b))
