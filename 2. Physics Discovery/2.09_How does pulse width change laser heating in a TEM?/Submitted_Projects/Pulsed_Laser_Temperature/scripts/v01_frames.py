import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- settings ---
FIG = "fig/"
OUT = "video/"
W, H, DPI = 19.2, 10.8, 100
BG = "#0f1115"
FG = "#f2f2f2"
ACC = "#ffb347"
# each scene: (seconds, title, [image files], [caption lines])
SCENES = [
    (8, "How does pulse width change laser heating in a TEM?",
     [], ["MIC Hackathon 3  |  Challenge 2.9 (Waviks)", "Sakibul Islam Sazzad",
          "WSex precursor on suspended graphene and MoSe2, 785 nm, 9.2 mW: 10 ms vs 300 us"]),
    (14, "Calibrating absorbed power with the CW check",
     ["f01_cw_thermometry.png"],
     ["EELS exciton shift (O'Donnell law): 15.3 K/mW (published ~17); geometry alone predicts ~106",
      "So only ~15% of nominal absorbed power heats the film (eta, fitted)"]),
    (18, "Heating and cooling: two timescales",
     ["f02_heating_curves.png"],
     ["Hole heats in <1 us; SiNx membrane keeps heating slowly for ms; one-T model (dotted) misses it",
      "300 us reaches 0.74x the 10 ms rise on MoSe2 (0.65-0.79), under both calibration hypotheses"]),
    (14, "Spatial profile: centre vs edge",
     ["f05_radial_profiles.png"],
     ["MoSe2 hole centre 150-550 K hotter than its edge at the end of 300 us (graphene: 10-70 K)",
      "Same at 10 ms: gradient forms in microseconds; image near the hole centre"]),
    (16, "Movies: both substrates crystallise from ~10 mW",
     ["f03_crystallinity_vs_power.png|0.0|0.5", "f04_region_S2.png|0.24|0.74"],
     ["Lattice onset 10.4 mW (graphene), 10.0 mW (MoSe2); MoSe2 at 9.2 mW: 0.26 nm lattice",
      "Equal onsets -> model overheats MoSe2; movie-consistent MoSe2 ~860 K (10 ms), ~715 K (300 us)"]),
    (14, "Recommendation",
     [], ["Test 300 us on MoSe2 as a 9.2-14 mW ladder: ~12.4 mW matches the 10 ms temperature",
          "25x less energy per pulse, ~45% less membrane heating 10 um away",
          "Onset shift ~1.35x = thermal threshold; larger = kinetics-limited"]),
    (12, "What could change it",
     [], ["Pulse-gated temperature (e.g. EELS at 0.3 vs 10 ms): ratio near 1 -> test at 9.2 mW",
          "785 nm absorptance of WSex/MoSe2 fixes the absolute temperatures",
          "Runnable notebook, power and pulse width at the top; code on GitHub"]),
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
