import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- settings ---
FIG = "figures/"
OUT = "work/video/"
W, H, DPI = 19.2, 10.8, 100
BG = "#0f1115"
FG = "#f2f2f2"
ACC = "#ffb347"
# each scene: (seconds, title, [image files], [caption lines])
SCENES = [
    (8, "Trust the Fill: inpainting that knows where it is guessing",
     [], ["MIC Hackathon 3  |  Challenge 1.27", "Sakibul Islam Sazzad",
          "AFM, PFM, KPFM and STEM images with missing data: fill them, and say how sure you are"]),
    (12, "Each image teaches its own model",
     ["f1_examples.png"],
     ["Six kinds of missing data: skipped lines, streaks, holes, dirt, dropped pixels, stopped scans",
      "Row 2: our fill.  Row 3: our uncertainty, large where we are guessing"]),
    (14, "Method: kriging with a covariance measured from the known pixels",
     [], ["1. Covariance of each image from its known pixels only: scan-line anisotropy, STEM lattice",
          "2. Kriging: best linear fill + variance for every missing pixel",
          "3. Stopped scans: relax to the mean at the image's own decorrelation rate",
          "4. Calibrate without ground truth: hide known pixels with the same mask, check coverage"]),
    (16, "Official server: better on every dataset",
     ["f2_scores.png"],
     ["CRPS 10-41 % lower, NRMSE 6-20 % lower than a harmonic-fill baseline (all 122 images)",
      "90 % intervals now cover 88-91 % of the truth (was 77-98 %)"]),
    (14, "Calibration learned without the answers held up",
     ["f3_calibration.png"],
     ["Left: coverage on hidden known pixels follows the diagonal for every dataset",
      "Right: the same calibration on the server's hidden truth, per mask type"]),
    (12, "Where it fails",
     ["server_error_maps/stem_rows_cutoff_dropped.png"],
     ["Server error map, STEM: columns = input, truth, our fill, |error|, our std, |error|/std",
      "Stopped scans and large holes stay hardest; shot noise limits STEM, yet coverage stays 0.91"]),
    (9, "Takeaways",
     [], ["Each image's own covariance + honest calibration beats a smooth fill",
          "Uncertainty is calibrated using only the measured pixels",
          "python run_all.py  |  predictions, scores, error maps on GitHub"]),
]

# --- draw one frame per scene ---
plan = []
for i, (sec, title, imgs, lines) in enumerate(SCENES):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.text(0.04, 0.92, title, color=ACC, fontsize=40, weight="bold", va="center")
    if len(imgs) == 0:
        y0 = 0.62
        for j, ln in enumerate(lines):
            size = 40 if (j == 0 and i == 0) else 30
            fig.text(0.06, y0 - j * 0.11, ln, color=FG, fontsize=size, va="center")
    else:
        n = len(imgs)
        for k, f in enumerate(imgs):
            parts = f.split("|")
            im = mpimg.imread(FIG + parts[0])
            if len(parts) == 3:
                c0 = int(float(parts[1]) * im.shape[1])
                c1 = int(float(parts[2]) * im.shape[1])
                im = im[:, c0:c1]
            ax = fig.add_axes([0.03 + k * 0.94 / n, 0.20, 0.94 / n - 0.01, 0.65])
            ax.imshow(im)
            ax.axis("off")
        for j, ln in enumerate(lines):
            fig.text(0.04, 0.12 - j * 0.06, ln, color=FG, fontsize=26, va="center")
    path = OUT + "scene%02d.png" % i
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    plan.append({"png": path, "sec": sec})
json.dump(plan, open(OUT + "plan.json", "w"), indent=1)
print("frames:", len(plan), "total seconds:", sum(p["sec"] for p in plan))
