import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
s = int(sys.argv[1]); r0 = int(sys.argv[2]); c0 = int(sys.argv[3]); size = int(sys.argv[4])
z = np.load(LAB + "e1_seed%d.npz" % s, allow_pickle=True)
dets, T, shapes, params, cxy, tiles = z["dets"], z["truth"], z["shapes"], z["params"], z["cxy"], z["tiles"]
rng = np.random.default_rng(s); sx = rng.uniform(-2e-6, 2e-6) * 1e9; sy = rng.uniform(-2e-6, 2e-6) * 1e9
off = np.array([cxy[0] - sx, cxy[1] - sy])
M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])     # pix(row,col) -> stage via @M
pxn = 2.936
img = tiles[0]
Minv = np.linalg.inv(M)
def to_pix(x, y):
    v = np.array([x - sx - off[0], y - sy - off[1]]) / pxn
    p = v @ Minv
    return p[0] + 511.5, p[1] + 511.5
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
sub = img[r0:r0 + size, c0:c0 + size]
lo, hi = np.percentile(sub, [1, 99])
for a in ax:
    a.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    a.set_xlim(c0, c0 + size); a.set_ylim(r0 + size, r0)
lo_, hi_, alo, ahi = params
for j in range(len(T)):
    r, c = to_pix(T[j, 0], T[j, 1])
    if not (r0 - 20 < r < r0 + size + 20 and c0 - 20 < c < c0 + size + 20):
        continue
    want = (lo_ <= T[j, 2] <= hi_) and (alo <= T[j, 3] <= ahi)
    col = {"rod": "lime", "cube": "cyan", "sphere": "yellow"}[str(shapes[j])]
    ax[1].plot([c], [r], "o", mfc="none", mec=col, ms=max(T[j, 2] / pxn, 3), mew=2 if want else 0.7)
    if want:
        ax[1].text(c + 5, r - 5, "%.0f/%.0f" % (T[j, 2], T[j, 5]), color="orange", fontsize=7)
for d in dets:
    r, c = to_pix(d[0] + off[0], d[1] + off[1])
    ax[1].plot([c], [r], "r+", ms=8)
    ax[0].plot([c], [r], "r+", ms=5)
ax[0].set_title("seed %d tile0 crop (r %d c %d) dets red" % (s, r0, c0))
ax[1].set_title("truth: lime=rod cyan=cube yellow=sphere; bold=wanted (label eqd/L)")
plt.tight_layout(); plt.savefig(LAB + "v1_seed%d_%d_%d.png" % (s, r0, c0), dpi=70)
