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
    (8, "When heat bends the image: a thermal-drift twin for AFM",
     [], ["MIC Hackathon 3  |  Challenge 2.10", "Sakibul Islam Sazzad, University of Central Florida",
          "Stage programme -> internal temperatures, sensors, x/y/z drift, distorted scans"]),
    (14, "Seven thermal nodes, four sensors, one PI-controlled heater",
     ["f1_twin_P1.png|0.0|1.0"],
     ["Time constants from seconds (cantilever) to tens of minutes (scanner, head, frame)",
      "So drift keeps going after the stage reaches its plateau"]),
    (14, "What the scan records",
     ["f2_scans.png"],
     ["Ramp: 0.5 um of drift inside one frame shears the lattice; hold: 40 -> 4 nm per frame",
      "Scanner warm-up adds a 1.3 % scale error; z drift becomes a line-offset staircase"]),
    (14, "Faster heating, longer settling; the first cycle is the odd one",
     ["f3_programmes.png"],
     ["Drift per frame at plateau: 59 nm (2 K/min), 187 nm (5), 383 nm (10)",
      "Clamp slip leaves +147 nm after cycle 1; cycles 2 and 3 repeat to 0.13 nm"]),
    (15, "Estimating hidden drift on a held-out programme",
     ["f4_estimation.png"],
     ["Uncalibrated twin: off by hundreds of nm. Sensors + one calibration run: y, z to a few nm",
      "Clamp slip is invisible to thermometers: one drift fix per frame brings x to 20 nm"]),
    (8, "Takeaways",
     [], ["Thermal lag of slow parts, not the stage, sets the drift during a hold",
          "Calibrate once, correct live during ramps; re-check after the first cycle",
          "python run_all.py  |  under a minute  |  github.com/SakibulIslamSazzad/mic3-afm-thermal-drift-twin"]),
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
