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
    (8, "Sample, instrument or beam?",
     [], ["MIC Hackathon 3  |  Challenge 1.10  |  TEM-view digital twin",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Something changed in a 5-frame series: the specimen, the microscope, or the beam?"]),
    (13, "Step 1: beam damage from physics",
     ["fig2_beam_physics.png"],
     ["Graphene above the ~86 kV knock-on threshold; apoferritin past ~10 e/A^2; UiO-66 always",
      "All 10 beam cases in the dev set are right"]),
    (14, "Step 2: what does not follow the stage log?",
     ["fig3_synthetic.png"],
     ["Residual drift, detector-fixed outliers, power-spectrum steps: 10 features",
      "Forest trained only on 300 series I made with the twin: 85 % out-of-fold"]),
    (12, "Dev cases it never saw: 81.7 vs 51.2",
     ["fig1_dev_score.png"],
     ["Contested graphene + apoferritin: 83.3; confident calls are 96 % right on synthetic",
      "Bonus: kind of fault (67 %) and onset frame for every instrument call"]),
    (9, "Takeaways",
     [], ["Let known physics decide what it can; look for what does not follow the stage",
          "Report confidence: half the calls are near-certain, the rest are flagged",
          "github.com/SakibulIslamSazzad/mic3-sample-instrument-beam"]),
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
