import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results.json"))
BUDGETS = R["budgets"]
LABELS = {"random": "Random", "grid": "Grid / farthest-point",
          "uncertainty": "Uncertainty (naive batch)",
          "uncertainty_diverse": "Uncertainty + diversity (ours)",
          "oracle": "Oracle error (naive batch)"}
COLORS = {"random": "#999999", "grid": "#4C78A8", "uncertainty": "#E45756",
          "uncertainty_diverse": "#1B7A43", "oracle": "#B279A2"}

for img in ["cell", "ihc"]:
    S = R["images"][img]["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for s in LABELS:
        xs = [b for b in BUDGETS if str(b) in S[s]]
        axes[0].errorbar(xs, [S[s][str(b)]["rmse_mean"] for b in xs],
                         yerr=[S[s][str(b)]["rmse_sd"] for b in xs],
                         label=LABELS[s], color=COLORS[s], marker="o", ms=4, capsize=2)
        axes[1].errorbar(xs, [S[s][str(b)]["f1_mean"] for b in xs],
                         yerr=[S[s][str(b)]["f1_sd"] for b in xs],
                         label=LABELS[s], color=COLORS[s], marker="o", ms=4, capsize=2)
    axes[0].set_xlabel("Measurement points (budget)"); axes[0].set_ylabel("Reconstruction RMSE")
    axes[0].set_title(f"{img}: error vs measurement budget")
    axes[1].set_xlabel("Measurement points (budget)"); axes[1].set_ylabel("Segmentation F1 (Otsu)")
    axes[1].set_title(f"{img}: F1 vs measurement budget")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"figs/budget_curves_{img}.png", dpi=200)
    plt.close(fig)

    hr = R["images"][img]["human_review"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(41)
    for key, lab, col in [("uncertainty", "Uncertainty routing (ours)", "#1B7A43"),
                          ("oracle", "Oracle routing (upper bound)", "#B279A2")]:
        axes[0].plot(x, hr[key][:41], label=lab, color=col)
        axes[1].plot(x, hr[key + "_f1"][:41], label=lab, color=col)
    axes[0].errorbar(x, hr["random_mean"][:41], yerr=hr["random_sd"][:41],
                     label="Random routing (20 seeds)", color="#999999", capsize=2)
    axes[1].errorbar(x, hr["random_f1_mean"][:41], yerr=hr["random_f1_sd"][:41],
                     label="Random routing (20 seeds)", color="#999999", capsize=2)
    axes[0].set_xlabel("Human tile reviews (budget)"); axes[0].set_ylabel("Accuracy")
    axes[0].set_title(f"{img}: accuracy per human review")
    axes[1].set_xlabel("Human tile reviews (budget)"); axes[1].set_ylabel("Segmentation F1")
    axes[1].set_title(f"{img}: F1 per human review")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"figs/human_review_{img}.png", dpi=200)
    plt.close(fig)

# reconstruction panels (cell, budget 256)
snap = np.load("snapshots.npz")
gt = np.load("ground_truth_cell.npy")
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
axes[0].imshow(gt, cmap="gray", vmin=0, vmax=1); axes[0].set_title("Ground truth (cell)")
for ax, s in zip(axes[1:], ["random", "uncertainty", "uncertainty_diverse"]):
    mu = snap[f"cell_{s}_256"].reshape(80, 80)
    pts = snap[f"cell_{s}_256_pts"]
    ax.imshow(mu, cmap="gray", vmin=0, vmax=1)
    ax.scatter(pts % 80, pts // 80, s=2, c="red")
    ax.set_title(f"{LABELS[s]}\n256 points")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig("figs/reconstruction_cell_256.png", dpi=200)
print("figs done")
