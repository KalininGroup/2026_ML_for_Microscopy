import json, math, sys, importlib.util, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np
LAB = "results/factory_runs/1218-005143_find_particles/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def ncc_ov(ref, mov, d):
    H, W = ref.shape
    dr, dc = int(round(d[0])), int(round(d[1]))
    r0, r1 = max(0, -dr), min(H, H - dr); c0, c1 = max(0, -dc), min(W, W - dc)
    if r1 - r0 < 48 or c1 - c0 < 48:
        return -1, 0
    a = mov[r0:r1, c0:c1]; b = ref[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12)), (r1 - r0) * (c1 - c0)


def pcc(ref, mov, ntop=4):
    H, W = ref.shape
    F = np.fft.fft2(ref) * np.conj(np.fft.fft2(mov))
    F /= np.maximum(np.abs(F), 1e-12)
    c = np.fft.ifft2(F).real
    best = (-2, None)
    cc = c.copy()
    for _ in range(ntop):
        a, b = np.unravel_index(int(np.argmax(cc)), cc.shape)
        for sa in (a, a - H):
            for sb in (b, b - W):
                n, _ = ncc_ov(ref, mov, (sa, sb))
                if n > best[0]:
                    best = (n, (sa, sb))
        cc[max(0, a - 8):a + 9, max(0, b - 8):b + 9] = -1
        cc[(a - 8) % H:(a + 9) % H or None, :] if False else None
    return best


seed = int(sys.argv[1])
z = np.load(LAB + "exp3_%d.npz" % seed); meta = json.load(open(LAB + "exp3_%d.json" % seed))
tiles = z["tiles"].astype(float); px = meta["px"]
pr = [S._prep(t) for t in tiles]
pro = np.array(meta["probes"])
print("seed", seed)
res = {}
for k in range(1, 9):
    n, d = pcc(pr[0], pr[k])
    tdisp = (pro[k] - pro[0]) / px          # true (x,y) displacement in px
    print(k, "cmd", meta["cmds"][k], "ncc %.2f" % n, "d(row,col)", d, "true dxy px", np.round(tdisp, 1))
