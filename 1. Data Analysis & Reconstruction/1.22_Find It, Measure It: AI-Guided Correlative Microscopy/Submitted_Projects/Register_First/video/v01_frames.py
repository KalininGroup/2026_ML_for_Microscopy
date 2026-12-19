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
    (8, "Find it, measure it: register first",
     [], ["MIC Hackathon 3  |  Challenge 1.22  |  Quantum Design FusionScope",
          "Sakibul Islam Sazzad, University of Central Florida",
          "SE, four-quadrant BSD, EDS and AFM on brass, a PS/LDPE polymer and a Nb3Sn wire"]),
    (14, "Brass: re-register, then explain the contrast",
     ["fig1_brass.png"],
     ["Stored coordinates were micrometres off: BSD height vs AFM r 0.14 -> 0.92, EDS r -0.14 -> 0.88",
      "BSD contrast is relief; phases come from EDS K lines; the pit is X-ray shadowing"]),
    (13, "Polymer: what BSD predicts about mechanics",
     ["fig2_polymer.png"],
     ["FIRE re-registered (r 0.02 -> 0.72); EDS only sees the Si substrate",
      "Dark BSD disks are 80 % compliant (LDPE in PS); bright disks behave like the matrix"]),
    (13, "Wire: scale by scale",
     ["fig3_wire.png"],
     ["Filaments stand 140 nm above the Cu (polishing relief); the 'Ta' map is not in the spectra",
      "683 subelements ranked by Sn/Nb: the outliers and the Nb barrier get measured next"]),
    (9, "Takeaways",
     [], ["Register on shared physics before comparing channels",
          "Each recommendation names its evidence and its uncertainty",
          "github.com/SakibulIslamSazzad/mic3-find-it-measure-it"]),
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
