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
    (8, "Defects and their in-gap states in MoS2, from conductive AFM",
     [], ["MIC Hackathon 3  |  Challenge 1.24", "Sakibul Islam Sazzad",
          "No prior locations, no prior voltages: correct drift, find defects, extract their I-V"]),
    (14, "Drift corrected using the defects themselves",
     ["f1_tracking_drift.png"],
     ["Topography is featureless, so frames are aligned by matching sign-free defect blobs",
      "Drift up to 3.9 nm per sweep; frames inside the gap get interpolated positions and a flag"]),
    (12, "Method",
     [], ["1. Defect = blob that recurs in >= 15 of 82 frames and stands out at >= 8 biases",
          "2. Row-matched contrast: each disk row minus the same row of the ring (cancels streaks)",
          "3. Four repeats per bias (2 scans x trace/retrace) give t = contrast / error",
          "4. Flag: indistinguishable (|t| < 3), position interpolated, near frame edge"]),
    (14, "I-V: strong defects suppress conduction-band current",
     ["f2_iv_curves.png"],
     ["Current onset at +0.6 V (n-type); defects A and B pass up to 2 nA less at +2 V",
      "Open markers: biases where the defect cannot be told apart from its surroundings"]),
    (16, "An occupied in-gap state, shifted by the sweep direction",
     ["f3_in_gap_state.png"],
     ["Inside the gap the same defects carry extra current: peak at -0.4 V sweeping down, -0.6 V up",
      "Same 0.2 V shift in the 10 nm frames (t = 8.7 and 18.6): reproducible, bias-history dependent"]),
    (9, "Takeaways",
     [], ["Two defect classes: suppressing (with an in-gap level) and enhancing",
          "Every bias where a defect is invisible or untracked is flagged",
          "python run_all.py (about 20 s)  |  code and results on GitHub"]),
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
