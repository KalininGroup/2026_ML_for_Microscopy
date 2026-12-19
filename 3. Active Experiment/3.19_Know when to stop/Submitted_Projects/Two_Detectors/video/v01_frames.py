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
    (8, "Know when to stop: SEM carbide fraction you can trust",
     [], ["MIC Hackathon 3  |  Challenge 3.19",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Measure, then accept, request another view, or abstain"]),
    (13, "A texture-aware segmenter, tested specimen by specimen",
     ["fig1_examples.png|0.0|1.0"],
     ["Gradient-boosted pixel classifier on multiscale texture features, one specimen held out",
      "Bottom row: a giant as-cast carbide the training data never showed -> predicted 0 %"]),
    (15, "Two cheap detectors beat one slow one",
     ["fig2_error_vs_cost.png"],
     ["BSE low 13.2 pp, + SE low 12.9 pp: below every starter control and the training mean",
      "High dwell costs 20-33x more and does not help: the limit is specimen shift, not noise"]),
    (13, "Disagreement between detectors flags risky regions",
     ["fig4_disagreement.png|0.0|1.0", "fig3_coverage_tradeoff.png|0.0|1.0"],
     ["Training folds: Spearman 0.48 (p = 0.017) between BSE-vs-SE gap and error",
      "Policy chosen on training specimens: coverage 0.67, accepted MAE 11.7 pp"]),
    (12, "Honest about where it fails",
     [], ["Quenched specimens: 5 of 8 accepted at 0.3-7.2 pp; abstains on the 14-18 pp regions",
          "As-cast: accepts a 62 pp miss; a post-hoc plausibility gate catches it (6.5 pp accepted)",
          "12 regions from 3 specimens: every number here is small-sample"]),
    (8, "Takeaways",
     [], ["Ask for a second detector before more dwell",
          "Use detector disagreement as the stopping signal",
          "python run_all.py  |  github.com/SakibulIslamSazzad/mic3-know-when-to-stop"]),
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
