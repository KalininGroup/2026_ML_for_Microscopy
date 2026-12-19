import json, math, importlib.util, sys
import numpy as np
from scipy import ndimage as ndi
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", BASE + "loop2/find_particles/try1/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)


def cands(sa, sb, k=8, zero_r=6):
    (a, Fa), (b, Fb) = sa, sb
    H, W = a.shape
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = ndi.gaussian_filter(np.real(np.fft.ifft2(cps)), 0.5, mode="wrap")
    zr = (np.arange(H)[:, None] + H // 2) % H - H // 2
    zq = (np.arange(W)[None, :] + W // 2) % W - W // 2
    cc = np.where((np.abs(zr) <= zero_r) & (np.abs(zq) <= zero_r), -np.inf, c)
    out = []
    for _ in range(k):
        i = int(np.argmax(cc)); pr, pc = divmod(i, W)
        for r in (pr, pr - H):
            for q in (pc, pc - W):
                n = sk._overlap_ncc(a, b, int(r), int(q))
                if n is not None:
                    out.append((n, (int(r), int(q))))
        dr_ = (np.arange(H)[:, None] - pr + H // 2) % H - H // 2
        dq_ = (np.arange(W)[None, :] - pc + W // 2) % W - W // 2
        cc = np.where((np.abs(dr_) <= 4) & (np.abs(dq_) <= 4), -np.inf, cc)
    out.sort(key=lambda t: -t[0])
    return out[:4]


seed = int(sys.argv[1])
z = np.load(LAB + "h5_seed%d.npz" % seed, allow_pickle=True)
tiles = z["tiles"]; px = float(z["px"][0])
print("ntiles", len(tiles), "px", px)
preps = [sk._prep(t.astype(float)) for t in tiles]
sm = [sk._small(p) for p in preps]
# zero-shift ncc between pairs (fixed pattern check)
for j in range(1, min(len(tiles), 6)):
    n0 = sk._overlap_ncc(sm[0][0], sm[j][0], 0, 0)
    cs = cands(sm[0], sm[j])
    print("tile", j, "zero-shift ncc %.3f" % n0, "top cands vs tile 0:", [(round(n, 3), d) for n, d in cs[:3]])
