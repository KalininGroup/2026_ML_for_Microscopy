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
    (8, "Ten seconds to a passing SEM image",
     [], ["MIC Hackathon 3  |  Challenge 3.24, tasks S1-a, S1-b, S1-c",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Resolution, Nyquist sampling and dose in one image, as fast as possible"]),
    (11, "1. Pick the probe from the instrument model",
     [], ["TwinColumn survey: every probe fails until astigmatism is corrected",
          "2 nm at 15 kV: 10 um aperture, 1.9 nA, d50 1.3 nm, 1 um focus window",
          "Large current: every 0.08 s frame carries enough signal"]),
    (12, "2. Focus and stigmate with fast frames",
     ["panel_before_after.png"],
     ["Seed 7 at start (left) and after the passes (right): focus, stig X / Y, focus, x3",
      "Parabola fits of a sharpness score; a window moves when its best point is on the edge"]),
    (11, "3. Just enough dose, then results",
     ["fig1_scores.png"],
     ["9 of 9 runs pass; mean score 0.88 vs 0.25 for the template; 6-10 s vs 110-170 s"]),
    (7, "Code",
     [], ["Only SmartSEM calls; no truth, no auto functions",
          "github.com/SakibulIslamSazzad/mic3-sem-dose"]),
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
