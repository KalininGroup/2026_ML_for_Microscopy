import json
import os
import numpy as np
from dataclasses import replace
from scipy.special import expit
from twinlitho import TwinLitho, PRESETS, geometry, metrics

# --- settings: candidate choices, scored only on validation layouts and shifts ---
SIZE = 80
OUT = "results"
VAL = [(f, s) for f in ("lines", "dots", "rings") for s in range(50, 56)]   # not train/test
SCHEDULES = [[12.0], [48.0], [12.0, 48.0], [12.0, 48.0, 192.0]]
PRIORS = [None, (0.10, 0.20), (0.15, 0.30), (0.20, 0.40)]   # (gain, core) widths
ITERS = 100
LR = 0.05
PENALTY = 1e-3
os.makedirs(OUT, exist_ok=True)

# --- validation shifts: own seed, wider than the prior, includes drift ---
process = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
nom = TwinLitho(process)
rs = np.random.default_rng(99)
valshift = []
for i in range(8):
    valshift.append(TwinLitho(replace(process, gain=float(rs.uniform(0.85, 1.15)),
                                      core=float(process.core * rs.uniform(0.8, 1.3)),
                                      dx=2 + int(rs.integers(-2, 3)),
                                      dy=-1 + int(rs.integers(-2, 3)))))

# --- grid: (schedule, nominal planner) then (best schedule, robust priors) ---
configs = [(tuple(s), None) for s in SCHEDULES] + [((12.0, 48.0, 192.0), p) for p in PRIORS[1:]]
report = []
for sched, prior in configs:
    nom_iou = []
    shift_iou = []
    for family, seed in VAL:
        mask = geometry(family, seed, SIZE, process.pitch)
        t = mask.astype(bool)
        win = 1.0 / t.sum()
        wout = 1.0 / (~t).sum()
        twins = [nom]
        if prior is not None:
            rr = np.random.default_rng(1000 + seed)
            for i in range(5):
                twins.append(TwinLitho(replace(process,
                                               gain=float(rr.uniform(1 - prior[0], 1 + prior[0])),
                                               core=float(process.core * rr.uniform(1 - prior[1] / 2,
                                                                                     1 + prior[1])))))
        d = np.clip(1.6 * mask, 0, process.cap)
        mo = np.zeros_like(d)
        v = np.zeros_like(d)
        k = 0
        for sh in sched:
            for it in range(ITERS):
                g = np.full(d.shape, PENALTY / d.size)
                for tw in twins:
                    z = sh * (tw.forward(d) - 1.0)
                    g = g + tw.adjoint(np.where(t, -win * expit(-z), wout * expit(z)) * sh) / len(twins)
                k += 1
                mo = 0.9 * mo + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                d = np.clip(d - LR * (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12),
                            0, process.cap)
        nom_iou.append(metrics(nom.forward(d) >= 1, mask, 0.5)["IoU"])
        shift_iou.append(np.mean([metrics(w.forward(d) >= 1, mask, 0.5)["IoU"] for w in valshift]))
    report.append(dict(schedule=list(sched), prior=prior, nominal_IoU=float(np.mean(nom_iou)),
                       val_shift_IoU=float(np.mean(shift_iou))))
    print(sched, prior, "nominal %.3f  validation shifts %.3f" % (np.mean(nom_iou), np.mean(shift_iou)))
json.dump(report, open(OUT + "/validation.json", "w"), indent=1)
print("saved", OUT + "/validation.json")
