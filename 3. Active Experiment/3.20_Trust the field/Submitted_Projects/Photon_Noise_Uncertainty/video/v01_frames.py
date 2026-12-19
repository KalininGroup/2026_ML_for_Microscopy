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
    (8, "Trust the field: when is a hologram phase good enough?",
     [], ["MIC Hackathon 3  |  Challenge 3.20", "Sakibul Islam Sazzad, University of Central Florida",
          "Accept, acquire more, or flag invalid - with a calibrated uncertainty"]),
    (14, "Method: pooled waves, photon-noise error bars, early decisions",
     [], ["1. Sum sideband waves over pairs before taking the phase: one wrap, not sixteen",
          "2. Standard error by photon-noise bootstrap through the same aperture",
          "    noise level measured in an empty Fourier aperture -> any detector",
          "3. Fringe SNR, half-vs-half stability, and futility stopping at every look"]),
    (14, "Same reliability at half the frames",
     ["f1_policies.png"],
     ["Held-out clean scenes: 45 correct, 0 wrong accepts at 12.3 frames (starter gate: 41, 0, 23.1)",
      "Biased reference fools every policy; drift is mostly caught by the half-split test"]),
    (13, "Hopeless scenes are stopped at the first look",
     ["f2_decision_map.png"],
     ["No fringes or too little signal for the budget -> invalid after 8 frames, not 32",
      "Accepts where the physics allows: high counts x visibility"]),
    (15, "Calibrated on synthetic truth and on 38 real vacuum holograms",
     ["f3_calibration.png"],
     ["Synthetic: (estimate - truth)/SE has sd 1.00",
      "Real data: measured-noise-floor model within 9 % on counting and linear detectors"]),
    (8, "Takeaways",
     [], ["Trust comes from a noise model you can check, not from a smooth map",
          "Stop early when more frames cannot help; a biased reference needs a second reference",
          "python run_all.py  |  github.com/SakibulIslamSazzad/mic3-trust-the-field"]),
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
