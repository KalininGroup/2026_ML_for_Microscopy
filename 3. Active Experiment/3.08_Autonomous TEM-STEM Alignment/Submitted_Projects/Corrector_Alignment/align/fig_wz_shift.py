# Figure: measured shadow shift per patch for one scan step (real Weizmann frames, block 90,90) against the
# fitted aberration function's prediction, and the per-block C1 / A1 / C3 agreement.
import sys; sys.path.insert(0, "align")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, measure as M
z = np.load("align/results/exp34_shifts_B6.npz")
res = np.load("align/results/exp34_coeffs_mirror0.npy")
K, STEP, cen = 75e-6 / 0.115, 7.06, (118.6, 120.7)
rot = np.radians(87.4)
Q = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
c = res[4]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
for k, s, col in (("dj4", Q @ [STEP, 0], "#1f77b4"), ("di4", Q @ [0, STEP], "#d62728")):
    r = z[k]
    ax[0].quiver(r[:, 0], r[:, 1], r[:, 2], r[:, 3], color=col, angles="xy", scale_units="xy", scale=1, width=0.004)
    # model: th2 solves grad W(th2) = grad W(th1) - s; one Newton step from th1 is enough at this size
    t1 = np.column_stack([(r[:, 0] - cen[0]) * K, (r[:, 1] - cen[1]) * K])
    g1 = np.einsum("dnk,k->nd", M.grad(t1[:, 0], t1[:, 1]), c)
    t2 = t1.copy()
    for _ in range(20):
        g2 = np.einsum("dnk,k->nd", M.grad(t2[:, 0], t2[:, 1]), c)
        eps = 1e-6
        J = np.stack([(np.einsum("dnk,k->nd", M.grad(t2[:, 0] + eps * (i == 0), t2[:, 1] + eps * (i == 1)), c) - g2) / eps for i in (0, 1)], -1)
        t2 = t2 - np.linalg.solve(J, (g2 - (g1 - s))[..., None])[..., 0]
    p = (t2 - t1) / K
    ax[0].quiver(r[:, 0], r[:, 1], p[:, 0], p[:, 1], color="k", angles="xy", scale_units="xy", scale=1, width=0.002, alpha=0.6)
ax[0].add_patch(plt.Circle(cen, 92.7, fill=False, color="0.6"))
ax[0].set_xlim(0, 256); ax[0].set_ylim(256, 0); ax[0].set_aspect(1)
ax[0].set_title("Real Ronchigrams, 5 counts/px: shadow shift per 7.06 A probe step\ncolor = measured (x step blue, y step red), black = fitted model", fontsize=9)
ax[0].set_xlabel("detector px"); ax[0].set_ylabel("detector px")
names = ["(40,40)", "(40,140)", "(140,40)", "(140,140)", "(90,90)"]
ab = [M.to_ab(v) for v in res]
x = np.arange(5)
ax[1].bar(x - 0.27, [a["C1"] for a in ab], 0.27, label="C1 (nm)", color="#1f77b4")
ax[1].bar(x, [a["A1"] for a in ab], 0.27, label="A1 (nm)", color="#ff7f0e")
ax[1].bar(x + 0.27, [a["C3"] * 10 for a in ab], 0.27, label="C3 (0.1 um)", color="#2ca02c")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=8); ax[1].set_xlabel("scan block (row, col)")
ax[1].set_title("Five independent scan blocks agree: C1 70.4 nm (68.6-73.0),\nA1 under 3 nm in 4 of 5, C3 within 1 um of 0 (probe-corrected)", fontsize=9)
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("align/results/fig_wz_probe_shift.png", dpi=150)
