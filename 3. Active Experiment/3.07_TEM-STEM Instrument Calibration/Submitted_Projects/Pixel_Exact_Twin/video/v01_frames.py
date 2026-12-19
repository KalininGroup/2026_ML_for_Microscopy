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
    (8, "Pixel-exact calibration of a TEM/STEM digital twin",
     [], ["MIC Hackathon 3  |  Challenge 3.7  |  TEM-view mystery instrument",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Recover 11 hidden instrument parameters from three acquisitions"]),
    (14, "Key idea: the twin renders the same atoms every time",
     [], ["Two simulations with the same settings correlate at r = 1.000",
          "So compare every pixel with the twin, using the exact Poisson likelihood",
          "Three small fits: diffraction -> HAADF-STEM -> TEM focal series",
          "Grid + pattern search + Newton steps; Hessian gives the error bars"]),
    (14, "The fitted twin explains mystery-A down to shot noise",
     ["fig1_mystery_fit.png|0.0|1.0"],
     ["Residuals have sd 1.00; Poisson deviance per pixel 1.001 (TEM), 0.997 (STEM)",
      "Correlation with the data: 0.98 / 0.997, against 0.05 / 0.69 for the default instrument"]),
    (12, "Thon rings match across the whole focal series",
     ["fig2_thon_rings.png"],
     ["Cs = 2.33 mm, convergence 0.105 mrad, focal spread 38.9 Å, nominal defoci confirmed"]),
    (14, "Validated on 12 instruments with known answers",
     ["fig3_benchmark.png"],
     ["Organizers' scorer: mean 83.5 (default instrument 13.5)",
      "Nine of eleven fields score 88-100"]),
    (13, "Cc and dE are one number in these data",
     ["fig4_cc_de.png|0.0|1.0"],
     ["The images only see the focal spread, measured within 1 %",
      "We submit the best-expected-score pair and a consistent working-twin profile"]),
    (8, "Takeaways",
     [], ["A deterministic twin turns calibration into exact likelihood fitting",
          "Say what the data cannot identify: a zero-loss EELS spectrum would split Cc from dE",
          "python run_all.py  |  github.com/SakibulIslamSazzad/mic3-twin-calibration"]),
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
