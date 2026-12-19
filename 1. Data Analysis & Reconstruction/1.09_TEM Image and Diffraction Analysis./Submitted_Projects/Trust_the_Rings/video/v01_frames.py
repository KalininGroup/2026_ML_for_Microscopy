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
    (8, "Trust the rings: CTF and diffraction against known truth",
     [], ["MIC Hackathon 3  |  Challenge 1.9  |  TEM-view digital twin",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Every case is simulated, so the right answer is exact"]),
    (14, "Where does TEM-view's own CTF fitter fail?",
     ["fig2_ctf_errors.png"],
     ["120 synthetic cases with known truth: all 7 reference failures are near focus",
      "My independent sector + grid fitter fails only once, but is less precise"]),
    (13, "Cross-check two fitters, remove the bias",
     ["fig1_ctf_by_dose.png"],
     ["Use the reference where the two agree, mine where they don't; learned offsets",
      "CTF score 90.7 (cross-validated) vs 85.7 for the reference, at every dose"]),
    (13, "Diffraction: specimen and lattice parameter",
     ["fig3_diffraction.png"],
     ["Friedel-paired spots, allowed reflections of fcc, diamond and simple cubic",
      "Specimen right in 60 of 60; a fitted together with the projector ellipticity"]),
    (9, "Takeaways",
     [], ["A twin with exact truth shows where analysis fails, not just how often",
          "Two different fitters that check each other beat either one alone",
          "github.com/SakibulIslamSazzad/mic3-ctf-diffraction"]),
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
