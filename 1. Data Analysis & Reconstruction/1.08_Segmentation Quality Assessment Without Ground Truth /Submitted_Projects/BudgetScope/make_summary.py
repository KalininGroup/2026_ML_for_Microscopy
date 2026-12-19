import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

def text_block(fig, x, y, s, size=9.8, weight="normal", width=92, lh=0.0185):
    for para in s.split("\n"):
        if not para.strip():
            y -= lh * 0.6; continue
        for line in textwrap.wrap(para, width):
            fig.text(x, y, line, fontsize=size, fontweight=weight, va="top")
            y -= lh * (size / 10.5)
    return y

with PdfPages("summary.pdf") as pdf:
    fig = plt.figure(figsize=(8.27, 11.69))
    y = 0.96
    y = text_block(fig, 0.08, y, "BudgetScope: accuracy per measurement, accuracy per human fix", 16, "bold", 46, 0.028)
    y = text_block(fig, 0.08, y - 0.005,
        "ML for Microscopy Hackathon 3 — Challenges 1.2 Learning the Scan / 1.8 Segmentation QA / 3.19 Know When to Stop / 3.20 Trust the Field\n"
        "Hiroto Yokoyama, Kansai University, Faculty of Business Data Science (undergraduate, online)", 10.5)
    y = text_block(fig, 0.08, y - 0.01, "Idea", 13, "bold")
    y = text_block(fig, 0.08, y,
        "Microscopy ML is usually scored by accuracy at full measurement. Real instruments and real experts "
        "do not have full measurement: scan time, dose, and expert attention are budgets. BudgetScope operates "
        "and evaluates a microscope agent under two explicit budgets — measurement points and human tile "
        "reviews. The agent proposes each batch and each review with a reason, waits for approval, and writes "
        "every proposal, approval, and budget state to an append-only ledger. It does not act without "
        "approval, and the ledger is the evidence. The evaluation protocol is FixBudget: fix the "
        "human-correction budget, then compare accuracy.")
    y = text_block(fig, 0.08, y - 0.01, "Method", 13, "bold")
    y = text_block(fig, 0.08, y,
        "Sparse-scan simulation on four real images (scikit-image cell, immunohistochemistry, retina, "
        "microaneurysms), block-averaged to an 80x80 measurement grid. A Gaussian process with a "
        "fixed RBF kernel reconstructs the full field from a measured subset. Five selection strategies are "
        "compared at identical budgets (64-800 points, 3 seeds, common jittered-grid start, batches of 32): "
        "random, grid/farthest-point, naive uncertainty (top-k GP std), uncertainty with a diversity discount "
        "(ours), and a naive oracle picking the largest true errors. Segmentation is Otsu thresholding of the "
        "reconstruction against Otsu of the ground truth; F1 is reported because the positive class is 4.9% of "
        "the cell image. At a fixed scan budget of 256 points, the field is split into 100 tiles and a human "
        "corrects tiles to ground truth; uncertainty, oracle, and random (20 seeds) routing are compared by "
        "accuracy and F1 per human review.")
    y = text_block(fig, 0.08, y - 0.01, "Findings (measured)", 13, "bold")
    y = text_block(fig, 0.08, y,
        "1. Naive uncertainty is a trap. At 256 points on the cell image, top-k uncertainty sampling is worse "
        "than random (RMSE 0.122 vs 0.074, means over 3 seeds): the batch clusters in one uncertain region and "
        "leaves the rest unmeasured. Even the naive oracle is worse than random. Batch selection without "
        "diversity collapses, on both images.\n"
        "2. Diversity discounting fixes it. Uncertainty plus a proximity penalty gives the lowest RMSE on the "
        "cell image (0.036 at 256 points, vs grid 0.039, random 0.074) and matches grid on the harder IHC "
        "image (0.138 vs grid 0.139, random 0.294). Same model, same budget: measurement order and spacing "
        "change error by 2-5x.\n"
        "3. Human reviews are worth routing. At 256 measured points on the cell image, uncertainty-routed "
        "review raises segmentation F1 from 0.924 to 0.995 with 5 reviews and 1.000 with 10. Random routing "
        "reaches only 0.951 after 40 reviews. On IHC, uncertainty routing reaches F1 0.889 at 10 reviews vs "
        "random 0.871 and oracle 0.907.\n"
        "4. The pattern replicates on all four images. At 256 points naive uncertainty is worse than random "
        "everywhere (cell 0.122 vs 0.074; IHC ~0.71 vs 0.294; retina 0.159 vs 0.150; microaneurysms 0.226 vs "
        "0.151) and diversity-discounted uncertainty is best or tied-best everywhere (0.036 / 0.138 / 0.067 / "
        "0.085).\n"
        "5. Noise separates strategies further. Cell image, 256 points, Gaussian noise sigma=0.05 on measured "
        "values: diversity-discounted uncertainty keeps F1 0.938, random collapses to 0.480, naive uncertainty "
        "to 0.249.\n"
        "6. A stopping rule you can run: stop when GP-predicted RMSE crosses a target. Cell image, target "
        "0.04 stops at 160 points with actual RMSE 0.041-0.044; predicted RMSE slightly underestimates actual, "
        "so set the target with that measured calibration offset.")
    pdf.savefig(fig); plt.close(fig)

    fig = plt.figure(figsize=(8.27, 11.69))
    y = 0.96
    y = text_block(fig, 0.08, y, "Results", 13, "bold")
    for img_file, cap in [
        ("figs/budget_curves_cell.png", "Figure 1. Cell image: reconstruction RMSE and segmentation F1 vs measurement budget (mean +/- sd, 3 seeds)."),
        ("figs/human_review_cell.png", "Figure 2. Cell image at 256 measured points: accuracy and F1 per human tile review. Random routing: mean +/- sd over 20 seeds."),
        ("figs/reconstruction_cell_256.png", "Figure 3. Reconstruction at 256 measured points (red dots), seed 0.")]:
        ax = fig.add_axes([0.06, y - 0.175, 0.88, 0.165]); ax.axis("off")
        ax.imshow(plt.imread(img_file))
        y -= 0.19
        y = text_block(fig, 0.08, y, cap, 9, width=110)
        y -= 0.012
    y = text_block(fig, 0.08, y, "Limitations, honestly", 13, "bold")
    y = text_block(fig, 0.08, y,
        "Simulation on four public images; no physical instrument, no challenge dataset, no dose or drift "
        "model. The GP (fixed kernel) is chosen for calibrated uncertainty; the routing framework is "
        "model-agnostic and any uncertainty-reporting reconstructor can replace it. Human correction is "
        "perfect tile correction, an upper-bound baseline; real experts are noisy. Scan strategies: 3 seeds.")
    y = text_block(fig, 0.08, y - 0.01, "Why this framing", 13, "bold")
    y = text_block(fig, 0.08, y,
        "Same protocol as my acoustic sensing (rare events in poultry houses) and elder-care monitoring "
        "(measure only when needed, route uncertainty to a human). Microscopy is the cleanest testbed: "
        "instrument, model, and expert each have a budget; score the system per unit of each. Code, "
        "figures, results, and the ledger demo are in the repository linked in the form.")
    pdf.savefig(fig); plt.close(fig)
print("summary.pdf done")
