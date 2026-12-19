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
    (8, "Wiggle and read: corrector tuning from the Ronchigram",
     [], ["MIC Hackathon 3  |  Challenge 3.8  |  Autonomous TEM/STEM alignment",
          "Sakibul Islam Sazzad, University of Central Florida",
          "A drifted probe corrector: C1, A1, B2, A2, C3, A3 hidden; the baseline scores 0"]),
    (14, "A known knob change is a ruler",
     [], ["Change defocus or stigmator by a known delta: every Ronchigram patch moves",
          "by u = H^-1 delta grad P, with H the Hessian of the aberration function",
          "H u = delta grad P is linear in all ten coefficients: one fit over 127 patches",
          "4 Ronchigrams per cycle, damped correction, average of the last cycles"]),
    (13, "From 2 mrad to 26 mrad flat",
     ["fig2_episode.png"],
     ["The first measurement already reads the hidden misalignment (B2 1604 vs 1591 nm)",
      "Measurement noise near alignment is averaged out over the last 14 cycles"]),
    (12, "Leaderboard 98.8 vs 46.8",
     ["fig1_scores.png"],
     ["Corrector 98.4 over 30 seeds (baseline 0); TEM focus + stig 99.1 (baseline 93.6)",
      "TEM: a 0.5 nm CTF-fit bias, first found in challenge 1.9, is removed"]),
    (9, "Takeaways",
     [], ["Wiggle a known knob, read the shifts, fit the whole aberration function",
          "Needs only a textured specimen, so it transfers to a real corrector",
          "github.com/SakibulIslamSazzad/mic3-auto-align"]),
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
