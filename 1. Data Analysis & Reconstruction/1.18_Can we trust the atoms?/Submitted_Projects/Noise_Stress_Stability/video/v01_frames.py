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
    (8, "Can we trust the atoms?",
     [], ["MIC Hackathon 3  |  Challenge 1.18", "Sakibul Islam Sazzad, University of Central Florida",
          "Does denoising reveal atom columns, or invent and delete them?"]),
    (13, "Method: fixed atom finder, five inputs, two trust tools",
     [], ["1. Starter atom finder on raw, Gaussian s1, s2, NL-means, TV input",
          "2. Stability: re-detect 24x with added noise at 1-3x the image's own level",
          "3. Audit: are columns added or removed by the filter real?",
          "All settings frozen on synthetic validation; test and experimental run once"]),
    (13, "On simulated images, smoothing helps",
     ["f1_noise_ladder.png"],
     ["Gaussian σ1 lifts test F1 from 0.84 to 0.97 and halves the position error",
      "Added columns are 96% real; removed ones are mostly noise peaks"]),
    (15, "On real particles, the filters delete real columns",
     ["f2_enhancement_audit.png"],
     ["Experimental: filters add ~0 columns and remove 32-105, of which 84-89% are real",
      "Every enhanced pipeline scores below raw (F1 0.944), despite sharper positions"]),
    (14, "Stability ranks detections better than the starter confidence",
     ["f3_confidence.png"],
     ["Column AUROC 0.59-0.73 vs 0.35-0.64 on synthetic test, all five pipelines",
      "Most-stable half of raw images: 2% failures instead of 21%"]),
    (14, "Failure case and limits",
     ["f4_failure_case.png|0.0|1.0"],
     ["Stable 'false positives' on the border look like unlabelled real columns",
      "On smoothed input stability saturates at 1: it measures smoothness, not truth"]),
    (8, "Takeaways",
     [], ["Audit an enhanced result against the raw detections before trusting it",
          "Noise-stress stability: a model-free trust score for raw images",
          "python run_all.py  |  code, predictions and figures on GitHub"]),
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
