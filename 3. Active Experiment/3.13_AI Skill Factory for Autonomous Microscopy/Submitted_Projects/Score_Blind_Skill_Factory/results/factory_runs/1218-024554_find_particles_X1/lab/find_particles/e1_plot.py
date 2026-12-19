import pickle, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "e1_%d.pkl" % seed, "rb"))
cx, cy = D["centre"]; ox, oy = D["off"]
X0, Y0 = cx + ox, cy + oy
px = D["px"] * 1e9
n = 1024
c = (n - 1) / 2
M = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]])  # (pr, pc) -> (X, Y)  : v = [pr,pc] @ M^T style
lo, hi = D["params"]["size_nm"]; a0, a1 = D["params"]["aspect"]


def to_px(X, Y):
    # inverse of X = X0 + (pr*0.9941 + pc*0.1085)*px ; Y = Y0 + (-pr*0.1085 + pc*0.9941)*px
    A = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]]) * px
    pr, pc = np.linalg.solve(A, np.array([X - X0, Y - Y0]))
    return pr + c, pc + c


dfs = sorted(D["imgs"].keys(), reverse=True)
r0, r1, c0, c1 = 350, 600, 350, 600
fig, axs = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 5.4))
for ax, df in zip(axs, dfs):
    im = D["imgs"][df]
    sub = im[r0:r1, c0:c1]
    lo_, hi_ = np.percentile(sub, [1, 99])
    ax.imshow(im, cmap="gray", vmin=lo_, vmax=hi_)
    for p in D["ps"]:
        r, cc = to_px(p["x_nm"], p["y_nm"])
        if r0 <= r < r1 and c0 <= cc < c1:
            s = p["size_nm"]
            asp = s["L"] / s["d"] if "L" in s else 1.0
            want = lo <= p["equivalent_diameter_nm"] <= hi and a0 <= asp <= a1
            col = "lime" if want else ("yellow" if "L" in s else "cyan")
            ax.plot(cc + 8, r + 8, "o", mfc="none", mec=col, ms=4)
    ax.set_xlim(c0, c1); ax.set_ylim(r1, r0)
    ax.set_title("defocus %+.1f um (rel)" % df)
plt.tight_layout()
plt.savefig(LAB + "e1_%d.png" % seed, dpi=70)
