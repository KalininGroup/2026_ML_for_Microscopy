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
    (8, "TEM-view physics audit: four findings",
     [], ["MIC Hackathon 3  |  Challenge 3.9  |  TEM-view commit 54f8bba1",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Each finding: a few lines of temview_kit, the physics it should follow, the impact, a fix"]),
    (11, "F1  Recorded images carry no shot noise",
     ["panel_f1.png", "panel_f2.png"],
     ["Bit-identical images from 10 to 10 000 e/A^2, even in the realistic view (noise only on screen)",
      "F2  The Ronchigram is the same for every specimen, thickness and stage position"]),
    (11, "F3  The restricted microscope reports the hidden calibration",
     ["panel_f3.png"],
     ["Pixel size, camera length and ellipticity: the true values reach every Sealed acquisition"]),
    (11, "F4  The CTF fitter is biased and fails near focus",
     ["panel_f4.png"],
     ["-1.1 nm too far underfocus on 80 images; all gross failures above -80 nm",
      "Removing the bias took my 3.8 TEM alignment from 97.0 to 99.1"]),
    (9, "Fixes",
     [], ["Poisson counts in acquire(); a specimen- and stage-seeded Ronchigram screen",
          "Nominal calibration in exports; a calibrated, ring-checked CTF fit",
          "github.com/SakibulIslamSazzad/mic3-physics-audit"]),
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
