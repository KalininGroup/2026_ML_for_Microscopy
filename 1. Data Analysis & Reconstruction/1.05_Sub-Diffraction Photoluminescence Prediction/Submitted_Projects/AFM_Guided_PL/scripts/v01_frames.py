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
    (9, "Sub-diffraction PL from correlated AFM",
     [], ["MIC Hackathon 3  |  Challenge 1.5", "Sakibul Islam Sazzad",
          "Halide perovskite film: PL at 0.5 um pixels  ->  predicted at 0.16 um, with error bars"]),
    (13, "The problem: optical PL is blurred, AFM is sharp",
     ["f01_quicklook.png"],
     ["Same 20 x 10 um region: topography, trEFM (tfp, shift), KPFM, PL",
      "PL is diffraction- and diffusion-limited; AFM resolves single wrinkles"]),
    (13, "Step 1: register PL onto AFM",
     ["f02_registration.png"],
     ["Template match vs PSF-blurred topography: flip + 275 deg, scale 1.00, NCC 0.75",
      "Each PL pixel becomes a footprint on the AFM grid (PSF sigma = 0.6 um)"]),
    (12, "Step 2: physics-constrained Bayesian inverse problem",
     [], ["y  =  F ( Phi beta  +  U s )  +  noise",
          "F: PSF x pixel box, from registration  |  Phi: 7 AFM features  |  s: smooth GP residual",
          "Must match measured PL after blurring  ->  exact posterior mean + per-pixel sd"]),
    (20, "Result: wrinkle-resolved PL with uncertainty",
     ["f04_reconstruction.png"],
     ["AFM-guided map (M3) resolves ~1 um ridge bands that deconvolution alone (M0) merges",
      "Per-pixel uncertainty: median 25 counts"]),
    (15, "Held-out validation: R2 0.71 vs 0.41, calibrated error bars",
     ["f05_cv_calibration.png"],
     ["5-fold spatial block CV, predicted through the forward operator",
      "Coverage 0.72 / 0.97 at 1 / 2 sigma (nominal 0.68 / 0.95)"]),
    (15, "Physics readout",
     ["f06_weights.png", "f09_trefm_transients.png|0.0|0.34"],
     ["PL brighter on ridges and where photo-charging (trEFM dip) is deeper",
      "Uniform: TRPL lifetimes 11-14 ns and ion-like trEFM recovery ~300 us  ->  generation, not recombination"]),
    (13, "Robustness and honest limits",
     ["f11_robustness.png", "f08_synthetic.png|0.0|0.75"],
     ["Nested CV R2 0.711 (no leak); +/-0.25 um, +/-1 deg, PSF 0.45-0.75 um: R2 0.68-0.72",
      "Synthetic truth: sub-PSF detail r = 0.98; AFM-invisible texture is lost (error bars over-confident)"]),
    (10, "Takeaways",
     [], ["Physics-first: registration + forward model + Bayesian fit, no black box",
          "71% of held-out PL variance from AFM, with calibrated uncertainty",
          "Runs in ~5 minutes on a laptop CPU  |  notebook, scripts and outputs on GitHub"]),
]

# --- draw one frame per scene ---
plan = []
for i, (sec, title, imgs, lines) in enumerate(SCENES):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.text(0.04, 0.92, title, color=ACC, fontsize=40, weight="bold", va="center")
    if len(imgs) == 0:
        y0 = 0.62
        for j, ln in enumerate(lines):
            size = 40 if (j == 0 and i in (0, 3)) else 30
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
