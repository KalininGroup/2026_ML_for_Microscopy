import json
import numpy as np
from dataclasses import replace
from scipy.ndimage import convolve1d
from scipy.special import expit
from twinlitho import TwinLitho, PRESETS, geometry, metrics, gaussian, shift

# --- settings ---
SIZE = 80
OUT = "results"
SHARP = [12.0, 48.0, 192.0]
ITERS = 100
LR = 0.05
PENALTY = 1e-3
GAINS = np.arange(0.70, 1.301, 0.01)     # search grid for the calibration fit
CORES = np.arange(0.70, 2.001, 0.05)
DRIFT = range(-6, 7)
LADDER = [1.0, 1.3, 1.7, 2.2, 3.0, 4.0]  # calibration doses (threshold units)
BLOCKS = [2, 3, 4, 6, 8]                  # square shot sizes (px)
FRESH_N = 6

# --- processes: nominal, public shift and fresh shifts (same seeds as s01) ---
process = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
nom = TwinLitho(process)
trials = {"public shift": replace(process, dx=4, dy=0, gain=0.87, core=1.35)}
rf = np.random.default_rng(31415)
for i in range(FRESH_N):
    g = float(rf.uniform(0.85, 1.15))
    c = float(process.core * rf.uniform(0.85, 1.35))
    dx = process.dx + int(rf.integers(-1, 2))
    dy = process.dy + int(rf.integers(-1, 2))
    trials["fresh %d" % i] = replace(process, gain=g, core=c, dx=dx, dy=dy)

# --- calibration pattern: square shots of several sizes at a dose ladder ---
calib = np.zeros((SIZE, SIZE))
for i in range(len(LADDER)):
    y0 = 6 + 12 * i
    for j in range(len(BLOCKS)):
        b = BLOCKS[j]
        x0 = 6 + 14 * j
        calib[y0:y0 + b, x0:x0 + b] = LADDER[i]     # square shots of growing size
calib[74:77, 2:14] = 2.5                            # asymmetric marker for drift

# --- precompute blurred calibration exposure for each core width ---
halo = gaussian(process.halo / process.pitch)
f = process.fraction
blurred = []
for c in CORES:
    kc = gaussian(c / process.pitch)
    a = convolve1d(convolve1d(calib, kc, axis=0, mode="constant"), kc, axis=1, mode="constant")
    b = convolve1d(convolve1d(calib, halo, axis=0, mode="constant"), halo, axis=1, mode="constant")
    blurred.append((1 - f) * a + f * b)

# --- for each trial: expose calibration, fit (gain, core, dx, dy), replan layouts ---
cases = [(fam, s) for fam in ("lines", "dots", "rings") for s in range(100, 104)]
report = {}
for name, true in trials.items():
    observed = TwinLitho(true).forward(calib) >= 1
    print(name, 'developed calibration pixels', int(observed.sum()))
    best = None
    for ci in range(len(CORES)):
        for g in GAINS:
            dev = g * blurred[ci]
            for dx in DRIFT:
                for dy in DRIFT:
                    err = np.count_nonzero((shift(dev, dx, dy) >= 1) ^ observed)
                    if best is None or err < best[0]:
                        best = (err, float(g), float(CORES[ci]), dx, dy)
    est = replace(process, gain=best[1], core=best[2], dx=best[3], dy=best[4])
    twin_est = TwinLitho(est)
    twin_true = TwinLitho(true)
    ious_nom = []
    ious_fb = []
    for fam, seed in cases:
        mask = geometry(fam, seed, SIZE, process.pitch)
        t = mask.astype(bool)
        win = 1.0 / t.sum()
        wout = 1.0 / (~t).sum()
        for which in ["nominal", "feedback"]:
            tw = nom if which == "nominal" else twin_est
            d = np.clip(1.6 * mask, 0, process.cap)
            mo = np.zeros_like(d)
            v = np.zeros_like(d)
            k = 0
            for sh in SHARP:
                for it in range(ITERS):
                    z = sh * (tw.forward(d) - 1.0)
                    g = tw.adjoint(np.where(t, -win * expit(-z), wout * expit(z)) * sh)
                    g = g + PENALTY / d.size
                    k += 1
                    mo = 0.9 * mo + 0.1 * g
                    v = 0.999 * v + 0.001 * g * g
                    step = (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12)
                    d = np.clip(d - LR * step, 0, process.cap)
            iou = metrics(twin_true.forward(d) >= 1, mask, process.pitch)["IoU"]
            if which == "nominal":
                ious_nom.append(iou)
            else:
                ious_fb.append(iou)
    report[name] = dict(true=dict(gain=true.gain, core=true.core, dx=true.dx, dy=true.dy),
                        estimated=dict(gain=best[1], core=best[2], dx=best[3], dy=best[4]),
                        calib_pixel_errors=int(best[0]),
                        iou_nominal_plan=float(np.mean(ious_nom)),
                        iou_feedback_plan=float(np.mean(ious_fb)))
    r = report[name]
    print("%-13s true g %.2f c %.2f d (%d,%d) | est g %.2f c %.2f d (%d,%d) | IoU %.3f -> %.3f" % (
        name, true.gain, true.core, true.dx, true.dy, best[1], best[2], best[3], best[4],
        r["iou_nominal_plan"], r["iou_feedback_plan"]))
np.save(OUT + "/calibration_pattern.npy", calib)
json.dump(report, open(OUT + "/feedback.json", "w"), indent=1)
print("saved", OUT + "/feedback.json")
