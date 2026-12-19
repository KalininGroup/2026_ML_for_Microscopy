"""Synthetic movie with known Si-C exchange jumps, pushed through the same tracking and jump analysis as the real
movie (track.py -> jump_vectors.py, unchanged, run in a scratch folder with MH3_DATA pointing at the synthetic data).
Truth: flat graphene lattice (C-C 1.42 A) over the real field of view, NSI substitutional 3-fold Si at least 8 A apart.
Per frame every Si makes Poisson(-ln(1 - P)) exchange steps with a random C neighbour (one step = 1.42 A along a bond).
Each frame gets a drift and a small affine distortion (random walks, sized like the real track.npz), the coordinate
list is truth + localisation noise SIG (0.082 A per coordinate) with 2 % of the atoms missing, and the image is a sum
of Gaussians (C 0.11, Si 0.30 above 0.02, sigma 0.45 A) plus pixel noise 0.066, as measured on the real frames.
Not included: holes, edges, contamination, Si pairs, finder bias next to Si, Si out-of-plane relaxation.
Usage: synth_movie.py [P=0.15] [seed=0]  -> synth_movie_p<P>_s<seed>.json"""
import os, sys, json, shutil, subprocess, tempfile, numpy as np
from scipy.spatial import cKDTree
PX, NT, N, NSI, SIG = 0.1587, 50, 512, 20, 0.082
P = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed); L = N * PX; HERE = os.path.dirname(os.path.abspath(__file__))
# honeycomb lattice, rotated, larger than the field of view (drift moves atoms in and out)
a = 2.46; a1, a2 = np.array([a, 0]), np.array([a / 2, a * np.sqrt(3) / 2]); n = int(2.2 * L / a)
ij = np.array([(i, j) for i in range(-n, n) for j in range(-n, n)])
pts = np.vstack([ij @ np.array([a1, a2]), ij @ np.array([a1, a2]) + (a1 + a2) / 3])
th = np.radians(17.0); pts = pts @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) + L / 2
pts = pts[(pts > -12).all(1) & (pts < L + 12).all(1)]; tree = cKDTree(pts)
nbr = [[j for j in tree.query_ball_point(p, 1.6) if j != i] for i, p in enumerate(pts)]
inner = np.where((pts > 14).all(1) & (pts < L - 14).all(1))[0]; si = []
for c in rng.permutation(inner):
    if all(np.hypot(*(pts[c] - pts[s])) > 8 for s in si): si.append(int(c))
    if len(si) == NSI: break
lam = -np.log(1 - P) if P > 0 else 0.0; SITES = [list(si)]
for t in range(1, NT):
    cur = list(SITES[-1])
    for k in range(NSI):
        for _ in range(rng.poisson(lam)):
            cand = [j for j in nbr[cur[k]] if j not in cur]
            if cand: cur[k] = int(rng.choice(cand))
    SITES.append(cur)
# frames: distortion, coordinate list, image
tmp = tempfile.mkdtemp(prefix="synthmovie_"); dd = os.path.join(tmp, "data"); os.makedirs(dd)
A, b = np.eye(2), np.zeros(2); S = np.zeros((NT, N, N, 1), np.float32); COORD = {}; ROWSITE = []
yy, xx = np.mgrid[-9:10, -9:10]; sg = 0.45 / PX
for t in range(NT):
    if t: A = A + rng.normal(0, 0.0008, (2, 2)); b = b + rng.normal(0, 0.35, 2)
    x = (pts - L / 2) @ A + L / 2 + b; issi = np.zeros(len(pts), bool); issi[SITES[t]] = True
    vis = np.where((x > 0.5).all(1) & (x < L - 0.5).all(1))[0]
    img = np.full((N, N), 0.02)
    for i in vis:
        r, c = x[i] / PX; r0, c0 = int(round(r)), int(round(c))
        if r0 < 9 or c0 < 9 or r0 >= N - 9 or c0 >= N - 9: continue
        img[r0 - 9:r0 + 10, c0 - 9:c0 + 10] += (0.30 if issi[i] else 0.11) * np.exp(-((yy - (r - r0)) ** 2 + (xx - (c - c0)) ** 2) / (2 * sg ** 2))
    S[t, :, :, 0] = np.clip(img + rng.normal(0, 0.066, (N, N)), 0, 1)
    keep = vis[(rng.random(len(vis)) > 0.02) | issi[vis]]; keep = rng.permutation(keep)
    COORD[t] = np.c_[(x[keep] + rng.normal(0, SIG, (len(keep), 2))) / PX, issi[keep].astype(float)]; ROWSITE.append(keep)
np.save(os.path.join(dd, "3DStack13-1-exp.npy"), S); np.save(os.path.join(dd, "3DStack13-1-coord.npy"), COORD, allow_pickle=True)
# the unchanged pipeline, in a scratch folder
wd = os.path.join(tmp, "ff22"); os.makedirs(wd)
for f in ("common.py", "track.py", "si_refine_lib.py", "jump_vectors.py"): shutil.copy(os.path.join(HERE, f), wd)
env = dict(os.environ, MH3_DATA=dd, MPLBACKEND="Agg")
for f in ("track.py", "jump_vectors.py"):
    r = subprocess.run([sys.executable, f], cwd=wd, env=env, capture_output=True, text=True)
    if r.returncode: sys.exit(f + " failed:\n" + r.stderr[-2000:])
    if f == "track.py": print(r.stdout.strip())
rows = np.array(json.load(open(os.path.join(wd, "jump_vectors.json")))["rows"])
# truth for every analysed Si-frame
kofsite = [{s: k for k, s in enumerate(st)} for st in SITES]; ev = []
for t, d, ang, land, i in rows:
    t, i = int(t), int(i); k = kofsite[t].get(int(ROWSITE[t][i]))
    if k is None: continue
    ev.append((np.hypot(*(pts[SITES[t + 1][k]] - pts[SITES[t][k]])), d, ang))
ev = np.array(ev); tr, d, ang = ev.T
TB = [("stay", tr < 0.1), ("one step 1.42 A", (tr > 1.3) & (tr < 1.5)), ("two or more steps", tr > 1.5)]
OB = [("< 0.5", d <= .5), ("0.5-1.1", (d > .5) & (d <= 1.1)), ("1.1-1.9", (d > 1.1) & (d <= 1.9)), ("1.9-2.9", d > 1.9)]
conf = {tn: {on: int((tm & om).sum()) for on, om in OB} for tn, tm in TB}
j1 = TB[1][1] & OB[2][1]
out = dict(P=P, seed=seed, n_analysed=len(ev), true_jump_frac=float((tr > 0.1).mean()), measured_jump_frac=float((d > 1.1).mean()),
           confusion_true_vs_measured_length=conf,
           one_step_measured_len_median=float(np.median(d[j1])) if j1.any() else None,
           one_step_angle=dict(n=int(j1.sum()), lt15=int((ang[j1] < 15).sum()), mid=int(((ang[j1] >= 15) & (ang[j1] < 45)).sum()),
                               gt45=int((ang[j1] >= 45).sum()), median=float(np.median(ang[j1])) if j1.any() else None,
                               p90=float(np.percentile(ang[j1], 90)) if j1.any() else None),
           stay_disp=dict(median=float(np.median(d[TB[0][1]])), p95=float(np.percentile(d[TB[0][1]], 95)), max=float(d[TB[0][1]].max())))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(HERE, f"synth_movie_p{P:g}_s{seed}.json"), "w"), indent=1)
if os.environ.get("KEEP"):  # keep the scratch folder and the truth for debugging
    np.savez(os.path.join(tmp, "truth.npz"), pts=pts, sites=np.array(SITES), rowsite=np.array(ROWSITE, dtype=object), rows=rows)
    shutil.rmtree(os.environ["KEEP"], ignore_errors=True); shutil.move(tmp, os.environ["KEEP"])
else: shutil.rmtree(tmp)
