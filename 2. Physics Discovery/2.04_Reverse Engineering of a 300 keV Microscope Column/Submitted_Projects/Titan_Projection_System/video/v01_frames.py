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
    (8, "Reverse-engineering the Titan projection system",
     [], ["MIC Hackathon 3  |  Challenge 2.4, level 1  |  18 hidden parameters",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Measure a few image quantities, fit the column's own ray model"]),
    (11, "Measurements: 117 settings, 83 of 3000 acquisitions",
     ["panel_images.png"],
     ["Grating in: image rotation (mod 90 deg)   |   Specimen out: spot centroid and radius",
      "Every lens stepped, lens pairs, and each image deflector with the lenses stepped"]),
    (11, "Model and fit",
     [], ["Public design traced with emtwin: paraxial map in 3 ms per setting",
          "At the true parameters: 1 um, 1-3 % and 0.3 deg agreement",
          "Staged, multi-start least squares + simulated-image bias correction",
          "Uncertainty: Gauss-Newton covariance x reduced chi-square"]),
    (12, "Practice seeds",
     ["fig1_errors.png"],
     ["Seed 3: score 0.604 (template about 0.40)   |   Seed 5: stuck fit, safe fallback 0.395"]),
    (9, "Limit and next step",
     [], ["The measurements are fine; the fit is non-convex (rotation swings > 90 deg)",
          "Next: global search on the fast model, and a defocus observable",
          "github.com/SakibulIslamSazzad/mic3-titan-column"]),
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
