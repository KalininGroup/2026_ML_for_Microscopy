import csv
import json
import os
import time
import numpy as np
from dataclasses import replace
from scipy.ndimage import convolve1d, gaussian_filter, distance_transform_edt
from scipy.special import expit
from twinlitho import TwinLitho, PRESETS, geometry, metrics

# --- settings (frozen on the validation split, see s00_validate.py) ---
SEED = 2026
SIZE = 80
OUT = "results"
SHARP = [12.0, 48.0, 192.0]   # sigmoid sharpness continuation of the development model
ITERS = 100                   # Adam steps per sharpness stage
LR = 0.05
PENALTY = 1e-3                # dose penalty (mean dose units)
ROBUST_N = 5                  # sampled processes added to the nominal one
ROBUST_GAIN = 0.15            # gain sampled in [1-g, 1+g]
ROBUST_CORE = 0.30            # core sigma sampled in [1-c/2, 1+c] x nominal
REFINE_ITERS = 60             # warm-start refinement steps at the final sharpness
FRESH_N = 6                   # fresh random process shifts per held-out layout
os.makedirs(OUT, exist_ok=True)

# --- nominal and shifted processes exactly as in the starter notebook ---
process = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
nom = TwinLitho(process)
shifted = TwinLitho(replace(process, dx=4, dy=0, gain=0.87, core=1.35))
rng = np.random.default_rng(SEED)
rng.normal(size=(2, SIZE, SIZE))          # notebook adjoint test draw
rng.normal(0, 0.04, 140)                  # notebook PSF calibration noise draw
train_cases = [(f, s) for f in ("lines", "dots", "rings") for s in range(12)]
test_cases = [(f, s) for f in ("lines", "dots", "rings") for s in range(100, 104)]
unseen_cases = [("bowtie", s) for s in range(200, 208)]

# --- starter ML baseline (same features, labels and rng sequence) ---
xs = []
ys = []
for family, seed in train_cases:
    mask = geometry(family, seed, SIZE, process.pitch)
    label = nom.inverse(mask)[0]
    adj = nom.adjoint(mask)
    cc = convolve1d(convolve1d(mask, nom.core, axis=0, mode="constant"),
                    nom.core, axis=1, mode="constant")
    f = np.stack([np.ones_like(mask), mask, adj, cc, adj**2, mask * adj], -1).reshape(-1, 6)
    ids = rng.choice(mask.size, size=1800, replace=False)
    xs.append(f[ids])
    ys.append(label.ravel()[ids])
x = np.concatenate(xs)
y = np.concatenate(ys)
reg = np.diag([0, 1, 1, 1, 1, 1]) * 0.005
w_starter = np.linalg.solve(x.T @ x / len(x) + reg, x.T @ y / len(x))

# --- our ML warm start: ridge on multiscale shape features, labels = our plans ---
xs = []
ys = []
t0 = time.time()
for family, seed in train_cases:
    mask = geometry(family, seed, SIZE, process.pitch)
    t = mask.astype(bool)
    win = 1.0 / t.sum()
    wout = 1.0 / (~t).sum()
    d = np.clip(1.6 * mask, 0, process.cap)
    mo = np.zeros_like(d)
    v = np.zeros_like(d)
    k = 0
    for sh in SHARP:
        for it in range(ITERS):
            z = sh * (nom.forward(d) - 1.0)
            g = nom.adjoint(np.where(t, -win * expit(-z), wout * expit(z)) * sh)
            g = g + PENALTY / d.size
            k += 1
            mo = 0.9 * mo + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            step = (mo / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-12)
            d = np.clip(d - LR * step, 0, process.cap)
    sd = np.clip(distance_transform_edt(mask) - distance_transform_edt(1 - mask), -8, 8) / 8
    cols = [np.ones_like(mask), mask, sd, sd**2, sd * mask, nom.adjoint(mask)]
    for s in [1, 2, 4, 8, 16]:
        b = gaussian_filter(mask, s, mode="constant")
        cols += [b, b * mask]
    xs.append(np.stack(cols, -1).reshape(-1, len(cols)))
    ys.append(d.ravel())
x = np.concatenate(xs)
y = np.concatenate(ys)
w_ours = np.linalg.solve(x.T @ x / len(x) + 1e-4 * np.eye(x.shape[1]), x.T @ y / len(x))
train_s = time.time() - t0
print("trained ML warm start in %.1f s" % train_s)

# --- robust planning ensemble: nominal + processes sampled around it ---
# the sampling range is a prior chosen on validation shifts, not the public shift
rr = np.random.default_rng(SEED + 1)
robust_twins = [nom]
for i in range(ROBUST_N):
    g = float(rr.uniform(1 - ROBUST_GAIN, 1 + ROBUST_GAIN))
    c = float(process.core * rr.uniform(1 - ROBUST_CORE / 2, 1 + ROBUST_CORE))
    robust_twins.append(TwinLitho(replace(process, gain=g, core=c)))

# --- fresh process shifts never seen by any planner (independent seed) ---
rf = np.random.default_rng(31415)
fresh = []
for i in range(FRESH_N):
    g = float(rf.uniform(0.85, 1.15))
    c = float(process.core * rf.uniform(0.85, 1.35))
    dx = process.dx + int(rf.integers(-1, 2))
    dy = process.dy + int(rf.integers(-1, 2))
    fresh.append(TwinLitho(replace(process, gain=g, core=c, dx=dx, dy=dy)))

# --- plan every layout with every method, score on every condition ---
methods = ["Uniform", "Physics 35", "ML", "ML + refine 5",
           "Ours SoftDev", "Ours SoftDev robust", "Ours ML", "Ours ML + refine 60"]
rows = []
doses = {}
for split_cases in [test_cases, unseen_cases]:
    for family, seed in split_cases:
        mask = geometry(family, seed, SIZE, process.pitch)
        t = mask.astype(bool)
        win = 1.0 / t.sum()
        wout = 1.0 / (~t).sum()
        for name in methods:
            tick = time.perf_counter()
            if name == "Uniform":
                d = 1.6 * mask
            elif name == "Physics 35":
                d = nom.inverse(mask)[0]
            elif name in ("ML", "ML + refine 5"):
                adj = nom.adjoint(mask)
                cc = convolve1d(convolve1d(mask, nom.core, axis=0, mode="constant"),
                                nom.core, axis=1, mode="constant")
                f = np.stack([np.ones_like(mask), mask, adj, cc, adj**2, mask * adj], -1)
                d = np.clip((f.reshape(-1, 6) @ w_starter).reshape(mask.shape), 0, process.cap)
                if name == "ML + refine 5":
                    d = nom.inverse(mask, steps=5, initial=d)[0]
            else:
                twins = [nom]
                sched = SHARP
                iters = ITERS
                d = np.clip(1.6 * mask, 0, process.cap)
                if name == "Ours SoftDev robust":
                    twins = robust_twins
                if name in ("Ours ML", "Ours ML + refine 60"):
                    sd = np.clip(distance_transform_edt(mask)
                                 - distance_transform_edt(1 - mask), -8, 8) / 8
                    cols = [np.ones_like(mask), mask, sd, sd**2, sd * mask, nom.adjoint(mask)]
                    for s in [1, 2, 4, 8, 16]:
                        b = gaussian_filter(mask, s, mode="constant")
                        cols += [b, b * mask]
                    f = np.stack(cols, -1).reshape(-1, len(cols))
                    d = np.clip((f @ w_ours).reshape(mask.shape), 0, process.cap)
                    sched = [SHARP[-1]]
                    iters = REFINE_ITERS
                    if name == "Ours ML":
                        iters = 0
                mo = np.zeros_like(d)
                v = np.zeros_like(d)
                k = 0
                for sh in sched:
                    for it in range(iters):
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
            ms = 1e3 * (time.perf_counter() - tick)
            doses[(family, seed, name)] = d
            evals = [("Held-out layouts", nom), ("Process shift", shifted)]
            if family == "bowtie":
                evals = [("Unseen bowties", nom)]
            for split, ev in evals:
                sc = metrics(ev.forward(d) >= 1, mask, process.pitch)
                rows.append(dict(split=split, family=family, seed=seed, method=name, ms=ms,
                                 mean_dose=float(d.mean()), **sc))
            if family != "bowtie":
                for j in range(len(fresh)):
                    sc = metrics(fresh[j].forward(d) >= 1, mask, process.pitch)
                    rows.append(dict(split="Fresh shifts", family=family, seed=seed * 10 + j,
                                     method=name, ms=ms, mean_dose=float(d.mean()), **sc))
        print("planned", family, seed)

# --- write per-layout CSV in the reference format and a summary ---
fields = ["split", "family", "seed", "method", "ms", "mean_dose", "IoU", "Dice", "edge_nm"]
with open(OUT + "/benchmark.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
summary = {}
for split in ["Held-out layouts", "Unseen bowties", "Process shift", "Fresh shifts"]:
    summary[split] = {}
    for name in methods:
        r = [x for x in rows if x["split"] == split and x["method"] == name]
        e = np.array([x["edge_nm"] for x in r])
        ok = e[np.isfinite(e)]
        summary[split][name] = dict(
            IoU=float(np.mean([x["IoU"] for x in r])), Dice=float(np.mean([x["Dice"] for x in r])),
            edge_nm=float(ok.mean()) if len(ok) else None, missing=int(len(e) - len(ok)), n=len(e),
            mean_dose=float(np.mean([x["mean_dose"] for x in r])),
            ms=float(np.mean([x["ms"] for x in r])))
        s = summary[split][name]
        print("%-17s %-21s IoU %.3f Dice %.3f missing %d/%d %.0f ms" % (
            split, name, s["IoU"], s["Dice"], s["missing"], s["n"], s["ms"]))
summary["ml_training_s"] = train_s
summary["fresh_processes"] = [dict(gain=f.process.gain, core=f.process.core,
                                   dx=f.process.dx, dy=f.process.dy) for f in fresh]
summary["robust_processes"] = [dict(gain=f.process.gain, core=f.process.core)
                               for f in robust_twins]
json.dump(summary, open(OUT + "/summary.json", "w"), indent=1)
keep = {}
for key in doses:
    if key[0] == "bowtie" and key[1] == 205:
        keep[key[2].replace(" ", "_").replace("+", "p")] = doses[key]
    if key[0] == "rings" and key[1] == 101:
        keep["rings101_" + key[2].replace(" ", "_").replace("+", "p")] = doses[key]
np.savez_compressed(OUT + "/example_doses.npz", **keep)
print("saved", OUT)
