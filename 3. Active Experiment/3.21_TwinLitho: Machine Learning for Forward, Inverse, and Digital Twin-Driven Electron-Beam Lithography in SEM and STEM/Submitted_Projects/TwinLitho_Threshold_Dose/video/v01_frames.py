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
    (8, "TwinLitho: dose maps that print what you asked for",
     [], ["MIC Hackathon 3  |  Challenge 3.21", "Sakibul Islam Sazzad, University of Central Florida",
          "Inverse e-beam dose design, robust planning, calibration feedback, digital twin"]),
    (14, "Optimise the threshold, not the exposure",
     [], ["Starter: least squares to 1.4 x target -> thin features never print",
          "Ours: logistic loss on sigmoid(k(E - 1)), sharpness 12 -> 48 -> 192, projected Adam",
          "Robust variant averages over sampled gain and blur; ML ridge gives a 3 ms warm start",
          "Same simulator, seeds and scoring as the starter; its numbers reproduce exactly"]),
    (14, "Held-out IoU 0.32 -> 0.999; bowties 0.80 -> 1.000",
     ["f1_benchmark.png"],
     ["Process shift: 0.08 -> 0.26 (robust); 6 fresh random shifts: 0.29 -> 0.57",
      "ML warm start: 0.63 in 3 ms (starter ML 0.21)"]),
    (15, "Unknown drift caps any open-loop plan; one calibration shot fixes it",
     ["f3_shift_feedback.png"],
     ["Robust plan fixes gain and blur, but a 1 nm drift caps IoU at 0.36 even for an oracle",
      "Fit gain, blur and drift from one calibration exposure -> IoU 0.97-1.00 on all shifts"]),
    (13, "Digital twin: plan for the dwell clock",
     ["f4_digital_twin.png"],
     ["At 50-100 pA one dwell tick is 0.7-1.3 threshold units: executed IoU drops to 0.64",
      "Optimising through the quantisation restores 1.00; recipes exported as JSON/CSV"]),
    (12, "Failure case: rings under shift",
     ["f2_failure_maps.png|0.0|1.0"],
     ["Starter misses ring outlines (0.56); ours exact at nominal",
      "Under drift the rings print displaced: blue missed, red extra (0.46)"]),
    (8, "Takeaways",
     [], ["Score what you print: the threshold objective is the lever",
          "Measure drift once, then replan: open-loop robustness is not enough",
          "python run_all.py  |  8 min on a CPU  |  github.com/SakibulIslamSazzad/mic3-twinlitho-dose"]),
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
