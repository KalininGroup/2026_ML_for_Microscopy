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
    (8, "Solve it, don't learn it: Bellman control for atomic fabrication",
     [], ["MIC Hackathon 3  |  Challenge 3.18  |  AtomFab Gym",
          "Sakibul Islam Sazzad, University of Central Florida",
          "Move Si dopants in graphene with an electron beam: reliably, with little exposure"]),
    (14, "The rates are in every observation, so the MDP is known",
     [], ["Each beam command: intended exchange, unintended landing, miss or damage",
          "Exact value iteration over every Si configuration reachable in the look-ahead",
          "Re-solved at every decision from the observation alone; no training data"]),
    (15, "Ties the best planner, beats greedy and dose-aware",
     ["fig1_completion.png"],
     ["200 paired episodes per task on the hybrid JAX MD backend, the challenge's own evaluate",
      "Trimer: 0.93 vs greedy 0.73 (p = 2e-8); starter Q-learners reach 9/16 and 4/16"]),
    (13, "Less exposure, and it knows its odds",
     ["fig2_tradeoff.png|0.0|1.0", "fig3_forecast.png|0.0|1.0"],
     ["8% less exposure than the library planner at the same completion",
      "Its value function forecasts success: 0.948 predicted vs 0.93 observed"]),
    (9, "Takeaways",
     [], ["When the transition model is known, compute the optimal policy: the ceiling for RL",
          "Use the value as a go / no-go forecast before irradiating",
          "github.com/SakibulIslamSazzad/mic3-atomfab-bellman"]),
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
