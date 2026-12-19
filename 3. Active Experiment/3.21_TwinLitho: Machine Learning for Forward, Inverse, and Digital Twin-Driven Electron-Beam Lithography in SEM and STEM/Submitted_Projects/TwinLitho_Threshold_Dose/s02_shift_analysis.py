import json
import numpy as np
from dataclasses import replace
from scipy.special import expit
from twinlitho import TwinLitho, PRESETS, geometry, metrics

# --- settings (same optimizer as s01_benchmark.py) ---
SIZE = 80
OUT = "results"
SHARP = [12.0, 48.0, 192.0]
ITERS = 100
LR = 0.05
PENALTY = 1e-3
ROBUST_N = 5
ROBUST_GAIN = 0.15
ROBUST_CORE = 0.30
SEED = 2026

# --- processes ---
process = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
nom = TwinLitho(process)
shift = replace(process, dx=4, dy=0, gain=0.87, core=1.35)
shifted = TwinLitho(shift)
single = {"drift only": TwinLitho(replace(process, dx=4, dy=0)),
          "gain only": TwinLitho(replace(process, gain=0.87)),
          "core only": TwinLitho(replace(process, core=1.35)),
          "gain + core": TwinLitho(replace(process, gain=0.87, core=1.35)),
          "full shift": shifted}
rr = np.random.default_rng(SEED + 1)
robust = [nom]
for i in range(ROBUST_N):
    g = float(rr.uniform(1 - ROBUST_GAIN, 1 + ROBUST_GAIN))
    c = float(process.core * rr.uniform(1 - ROBUST_CORE / 2, 1 + ROBUST_CORE))
    robust.append(TwinLitho(replace(process, gain=g, core=c)))
planners = {"nominal plan": [nom], "robust plan": robust,
            "oracle: gain+core known, drift not": [TwinLitho(replace(shift, dx=2, dy=-1))],
            "oracle: full shift known": [shifted]}
cases = [(f, s) for f in ("lines", "dots", "rings") for s in range(100, 104)]

# --- plan with each planner, score under each condition ---
res = {}
for pname in planners:
    res[pname] = {k: [] for k in single}
    res[pname]["nominal"] = []
for family, seed in cases:
    mask = geometry(family, seed, SIZE, process.pitch)
    t = mask.astype(bool)
    win = 1.0 / t.sum()
    wout = 1.0 / (~t).sum()
    for pname, twins in planners.items():
        d = np.clip(1.6 * mask, 0, process.cap)
        mo = np.zeros_like(d)
        v = np.zeros_like(d)
        k = 0
        for sh in SHARP:
            for it in range(ITERS):
                g = np.full(d.shape, PENALTY / d.size)
                for tw in twins:
                    z = sh * (tw.forward(d) - 1.0)
                    gt = np.where(t, -win * expit(-z), wout * expit(z)) * sh
                    g = g + tw.adjoint(gt) / len(twins)
                k += 1
                mo = 0.9 * mo + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                step = (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12)
                d = np.clip(d - LR * step, 0, process.cap)
        res[pname]["nominal"].append(metrics(nom.forward(d) >= 1, mask, 0.5)["IoU"])
        for cname, tw in single.items():
            res[pname][cname].append(metrics(tw.forward(d) >= 1, mask, 0.5)["IoU"])
    print("done", family, seed)

# --- summary ---
out = {}
for pname in res:
    out[pname] = {k: float(np.mean(v)) for k, v in res[pname].items()}
    print("%-36s" % pname, " ".join("%s %.3f" % (k, v) for k, v in out[pname].items()))
json.dump(out, open(OUT + "/shift_analysis.json", "w"), indent=1)
print("saved", OUT + "/shift_analysis.json")
