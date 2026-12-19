import json, math, importlib.util, sys
import numpy as np
from scipy import ndimage as ndi
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", BASE + "loop1/find_particles/try3/skill.py")
sk3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk3)


def band(x):
    x = x - ndi.gaussian_filter(x, 12)
    x = ndi.gaussian_filter(x, 1.2)
    return x - x.mean()


def overlap_ncc(a, b, d):
    H, W = a.shape
    dr, dc = int(round(d[0])), int(round(d[1]))
    b0, b1 = max(0, dr), H + min(0, dr)
    e0, e1 = max(0, dc), W + min(0, dc)
    if b1 - b0 < 100 or e1 - e0 < 100:
        return None
    B = b[b0:b1, e0:e1]
    A = a[b0 - dr:b1 - dr, e0 - dc:e1 - dc]
    if B.size < 0.12 * H * W:
        return None
    A = A - A.mean(); B = B - B.mean()
    return float((A * B).sum() / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-12))


def cands(Aprep, Bprep, k=8):
    a, b = band(Aprep), band(Bprep)
    H, W = a.shape
    h = np.hanning(H)[:, None] * np.hanning(W)[None, :]
    Fa, Fb = np.fft.fft2(a * h), np.fft.fft2(b * h)
    cps = Fb * np.conj(Fa)
    cps /= np.abs(cps) ** 0.7 + 1e-12
    c = ndi.gaussian_filter(np.real(np.fft.ifft2(cps)), 0.7, mode="wrap")
    cc = c.copy()
    out = []
    for _ in range(k):
        i = int(np.argmax(cc)); pr, pc = divmod(i, W)
        for r in (pr, pr - H):
            for q in (pc, pc - W):
                n = overlap_ncc(a, b, (r, q))
                if n is not None:
                    out.append((n, np.array([r, q], float), float(c[pr, pc])))
        rr = (np.arange(H)[:, None] - pr + H // 2) % H - H // 2
        qq = (np.arange(W)[None, :] - pc + W // 2) % W - W // 2
        cc = np.where((np.abs(rr) <= 6) & (np.abs(qq) <= 6), -np.inf, cc)
    out.sort(key=lambda t: -t[0])
    return out


if __name__ == "__main__":
    for seed in (2, 392):
        z = np.load(LAB + "h4_seed%d.npz" % seed, allow_pickle=True)
        out = json.loads(str(z["out"]))
        tiles = z["tiles"]; px = float(z["px"][0])
        preps = [sk3._prep(t.astype(float)) for t in tiles]
        poses = np.array(out["tile_poses_nm"])
        G = np.array(out["G_matrix"]); Gn, sc, det, ang = sk3._frame_matrix(G); Ginv = np.linalg.inv(Gn)
        print("seed", seed, "ntiles", len(tiles), "tile poses", poses.round(0).tolist())
        for j in range(1, len(tiles)):
            res = []
            for i in range(len(tiles)):
                if i == j:
                    continue
                cs = cands(preps[i], preps[j])
                if not cs:
                    continue
                n, d, pk = cs[0]
                n2 = max([c[0] for c in cs if np.hypot(*(c[1] - d)) > 8] + [0.0])
                s_nm = np.array([d[1], d[0]]) * px
                pose_j = poses[i] - Ginv @ s_nm   # using saved pose of ref i
                res.append((i, round(n, 3), round(n2, 3), pose_j.round(0).tolist()))
            print(" tile", j, "saved pose", poses[j].round(0).tolist())
            for r in res:
                print("     ref", r[0], "ncc %.3f second %.3f pose" % (r[1], r[2]), r[3])
