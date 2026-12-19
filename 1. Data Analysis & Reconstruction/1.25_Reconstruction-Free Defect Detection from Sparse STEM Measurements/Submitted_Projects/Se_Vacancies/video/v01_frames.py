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
    (8, "Finding vacancies in WSe2 without reconstructing the image",
     [], ["MIC Hackathon 3  |  Challenge 1.25", "Sakibul Islam Sazzad",
          "Sparse STEM: detect defects directly from the pixels you measured"]),
    (12, "The question: reconstruct first, or detect directly?",
     ["f3_example_frame60.png"],
     ["107 HAADF frames (EMSeek WSe2, CC BY 4.0). Train on frames 1-35, test once on 72 held-out frames",
      "Both pipelines get identical measured pixels, candidates, classifier and threshold rule"]),
    (12, "Method: physics front end + per-site classifier",
     [], ["1. Fit the periodic lattice to measured pixels only  ->  candidate atomic columns",
          "2. Direct: measured deficit at 1-3 px scales  |  Reconstruct: harmonic fill, same features",
          "3. Gradient-boosted classifier, threshold frozen on training frames",
          "4. NMS 8 px, one-to-one matching within 5 px (103 pm)"]),
    (16, "Result: direct = reconstruction, and faster",
     ["f1_metrics_vs_budget.png"],
     ["20 % random pixels: direct F1 0.785 [0.780-0.791] vs reconstruct 0.777; 2.8 vs 3.3 s/frame",
      "Learned classifier +0.06 to +0.15 F1 over a threshold; row-skip scan at 20 %: only F1 0.49"]),
    (16, "Physics: these are Se vacancies",
     ["f2_defect_identity.png"],
     ["Pixel size 20.5 pm from the lattice. Blue labels: Se2 column at 0.50x intact  ->  single V_Se",
      "Green labels: ~0x  ->  double V_Se2.  Effective Z exponent 1.28 (not 1.7)"]),
    (15, "Where it fails",
     ["f4_failures.png"],
     ["V_Se2 recall 0.99; faint V_Se (0.76) causes the misses",
      "19 % of false alarms are vacancy-dark in the full frame (1.5 % of intact sites): missing labels"]),
    (10, "Takeaways",
     [], ["Reconstruction is not needed: direct detection matches it from 4.7 % of pixels up",
          "Where you sample matters more than the algorithm",
          "Defects identified physically: single and double Se vacancies",
          "python run_all.py  |  notebook, figures and code on GitHub"]),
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
