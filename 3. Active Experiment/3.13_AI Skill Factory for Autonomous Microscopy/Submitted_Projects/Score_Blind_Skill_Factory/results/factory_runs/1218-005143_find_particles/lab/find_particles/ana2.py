import json, math, sys, importlib.util, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-005143_find_particles/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)


def featmap(a):
    bg = ndi.gaussian_filter(a, 30, mode="nearest")
    s = ndi.gaussian_filter(a / np.maximum(bg, 1e-9) - 1.0, 1.0)
    sig = 1.4826 * np.median(np.abs(s - np.median(s)))
    return np.clip(-s / sig - 3.0, 0.0, 15.0)


def xcorr_shift(fr, fm, min_dim=64):
    H, W = fr.shape
    sh = (2 * H, 2 * W)
    R = np.fft.rfft2
    I = lambda x: np.fft.irfft2(x, sh)
    Fr, Fm, O = R(fr, sh), R(fm, sh), R(np.ones((H, W)), sh)
    c = I(Fr * np.conj(Fm))
    er = I(R(fr * fr, sh) * np.conj(O))
    em = I(O * np.conj(R(fm * fm, sh)))
    nov = np.rint(I(O * np.conj(O)))
    ncc = c / np.sqrt(er * em + 1e-9)
    rows = np.arange(2 * H); rows = np.where(rows <= H, rows, rows - 2 * H)
    cols = np.arange(2 * W); cols = np.where(cols <= W, cols, cols - 2 * W)
    ovr = H - np.abs(rows)[:, None]; ovc = W - np.abs(cols)[None, :]
    ok = (ovr >= min_dim) & (ovc >= min_dim) & (nov > 0)
    ncc = np.where(ok, ncc, -1)
    a, b = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    pk = float(ncc[a, b])
    da = db = 0.0
    if 0 < a < 2 * H - 1 and 0 < b < 2 * W - 1:
        for ax in (0, 1):
            y0, y1, y2 = (ncc[a - 1, b], ncc[a, b], ncc[a + 1, b]) if ax == 0 else (ncc[a, b - 1], ncc[a, b], ncc[a, b + 1])
            den = y0 - 2 * y1 + y2
            v = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            if ax == 0: da = float(np.clip(v, -1, 1))
            else: db = float(np.clip(v, -1, 1))
    return (rows[a] + da, cols[b] + db), pk


seed = int(sys.argv[1])
z = np.load(LAB + "exp3_%d.npz" % seed); meta = json.load(open(LAB + "exp3_%d.json" % seed))
tiles = z["tiles"].astype(float); px = meta["px"]; pro = np.array(meta["probes"]); ij = meta["ij"]
fm = [featmap(t) for t in tiles]
P = {0: np.zeros(2)}
trueP = {0: np.zeros(2)}
for k in range(1, 9):
    a, b = ij[k]
    ref = 0 if (a == 0 or b == 0) else next(j for j in range(1, 9) if ij[j] == [a, 0])
    d, pk = xcorr_shift(fm[ref], fm[k])
    P[k] = P[ref] + np.array(d)
    td = (pro[k] - pro[ref]) / px
    print(k, "ref", ref, "ncc %.2f" % pk, "d", np.round(d, 1), "|d| %.1f |true| %.1f" % (np.hypot(*d), np.hypot(*td)), "true xy", np.round(td, 1), flush=True)
# fit orthogonal map from (row,col) displacement to true (x,y)
A = np.array([P[k] for k in range(1, 9)]); B = np.array([(pro[k] - pro[0]) / px for k in range(1, 9)])
U, _, Vt = np.linalg.svd(B.T @ A); T = U @ Vt
print("T (rowcol->xy)", np.round(T, 3).tolist(), "rot deg", math.degrees(math.atan2(T[1, 0], T[0, 0])), "det", np.linalg.det(T))
print("P residual px (fit vs true):", np.round(np.linalg.norm(A @ T.T - B, axis=1), 1))
# detection evaluation
params = meta["params"]; ps = meta["particles"]
c0 = np.array([511.5, 511.5])
tc = pro[0]
sel_t = [p for p in ps if abs(p["x"] - tc[0]) <= 3000 and abs(p["y"] - tc[1]) <= 3000 and params["size_nm"][0] <= p["d"] <= params["size_nm"][1] and params["aspect"][0] <= p["a"] <= params["aspect"][1]]
print("truth selected", len(sel_t), "all in region", sum(1 for p in ps if abs(p["x"] - tc[0]) <= 3000 and abs(p["y"] - tc[1]) <= 3000))


def score(found, truth):
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(truth):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["d"] + 5:
                used.add(i); tp += 1; break
    pr = tp / len(found) if found else 0; rc = tp / len(truth) if truth else 1
    return tp, len(found), pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0)


centres = {k: P[k] + c0 for k in P}
for ks in (3.0, 4.0, 6.0):
    cand = []
    for k in range(9):
        blobs, sig = S._detect(tiles[k], px, k_sigma=ks)
        for b in blobs:
            g = np.array([b["row"], b["col"]]) + P[k]
            dist = {j: np.max(np.abs(g - centres[j])) for j in centres}
            if min(dist, key=dist.get) != k: continue
            xy = tc + T @ (g - c0) * px
            d_eq, q = S._est(b)
            cand.append((xy, d_eq, q, b))
    for lab, qlo, qhi in (("q-as-task", params["aspect"][0] * 0.85 if params["aspect"][0] > 1 else 0, params["aspect"][1] * 1.2),):
        sel = [c for c in cand if params["size_nm"][0] <= c[1] <= params["size_nm"][1] and qlo <= c[2] <= qhi
               and abs(c[0][0] - tc[0]) <= 3000 and abs(c[0][1] - tc[1]) <= 3000]
        print("k=%.1f ncand %d sel %d" % (ks, len(cand), len(sel)), "tp/found/prec/rec/f1 %d %d %.2f %.2f %.2f" % score([tuple(c[0]) for c in sel], sel_t))
    if ks == 4.0:   # bias of the size estimate vs truth (all matched candidates, any filter)
        by = {}
        for xy, d_eq, q, b in cand:
            for p in ps:
                if math.hypot(p["x"] - xy[0], p["y"] - xy[1]) <= 0.5 * p["d"] + 5:
                    by.setdefault(p["shape"], []).append((d_eq / p["d"], q, p["a"])); break
        for sh, v in by.items():
            v = np.array(v); print("  matched", sh, len(v), "d_est/d_true median %.2f (p10 %.2f p90 %.2f)" % (np.median(v[:, 0]), *np.percentile(v[:, 0], [10, 90])),
                                   "q median %.2f p90 %.2f true a median %.2f" % (np.median(v[:, 1]), np.percentile(v[:, 1], 90), np.median(v[:, 2])))
        allt = [p for p in ps if abs(p["x"] - tc[0]) <= 3000 and abs(p["y"] - tc[1]) <= 3000]
        hit = sum(1 for p in allt if any(math.hypot(p["x"] - c[0][0], p["y"] - c[0][1]) <= 0.5 * p["d"] + 5 for c in cand))
        print("  any-size detection recall: %d / %d truth particles have a candidate" % (hit, len(allt)))
