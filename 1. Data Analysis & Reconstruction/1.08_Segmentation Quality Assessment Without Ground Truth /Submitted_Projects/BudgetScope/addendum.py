"""BudgetScope addendum: generality (2 more real images), noise robustness,
and an explicit stopping rule (challenge 3.19: know when to stop)."""
import json, time
import numpy as np
from multiprocessing import Pool
from skimage import data
from skimage.transform import resize
from experiment import GRID, BUDGETS, BATCH, coords, fit_predict, metrics, run_strategy, load_grid
from skimage.filters import threshold_otsu

def load_extra(name):
    if name == "retina":
        im = data.retina().astype(float).mean(axis=2)
    elif name == "microaneurysms":
        im = data.microaneurysms().astype(float)
    else:
        raise ValueError(name)
    h, w = im.shape; s = min(h, w)
    im = im[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
    im = resize(im, (GRID, GRID), anti_aliasing=True)
    return (im - im.min()) / (im.max() - im.min())

def job(args):
    name, strat, seed = args
    img = load_extra(name)
    res, _ = run_strategy(img, strat, seed)
    return name, strat, seed, {str(k): v for k, v in res.items()}

def stopping(img, seed, target_pred_rmse):
    """Sequential uncertainty_diverse; stop when GP-predicted RMSE <= target.
    Predicted RMSE = sqrt(mean posterior variance). Report actual RMSE at stop."""
    Xall = coords(); yall = img.ravel(); thr = threshold_otsu(img)
    rng = np.random.default_rng(seed)
    init = [(i*10+rng.integers(0,10))*GRID + (j*10+rng.integers(0,10))
            for i in range(8) for j in range(8)]
    measured = list(dict.fromkeys(init)); trace = []
    while True:
        mu, std = fit_predict(Xall[measured], yall[measured], Xall)
        pred_rmse = float(np.sqrt(np.mean(std**2)))
        actual = metrics(mu, yall, thr)
        trace.append({"n": len(measured), "pred_rmse": pred_rmse,
                      "actual_rmse": actual["rmse"], "f1": actual["f1"]})
        if pred_rmse <= target_pred_rmse or len(measured) >= 1600:
            return trace
        unmeasured = np.setdiff1d(np.arange(GRID*GRID), measured)
        score = std[unmeasured].copy(); cand = unmeasured.copy(); pick = []
        for _ in range(BATCH):
            k = int(np.argmax(score)); pick.append(cand[k])
            dist = np.sqrt(((Xall[cand]-Xall[cand[k]])**2).sum(-1))
            score = score * (1 - np.exp(-(dist/0.05)**2)); score[k] = -1
        measured.extend(pick)

def noisy(img, strat, seed, sigma):
    Xall = coords(); yall = img.ravel(); thr = threshold_otsu(img)
    rng = np.random.default_rng(seed)
    init = [(i*10+rng.integers(0,10))*GRID + (j*10+rng.integers(0,10))
            for i in range(8) for j in range(8)]
    measured = list(dict.fromkeys(init))
    while len(measured) < 256:
        yobs = yall[measured] + rng.normal(0, sigma, len(measured))
        mu, std = fit_predict(Xall[measured], yobs, Xall)
        unmeasured = np.setdiff1d(np.arange(GRID*GRID), measured)
        if strat == "random":
            pick = rng.choice(unmeasured, size=BATCH, replace=False)
        elif strat == "uncertainty":
            pick = unmeasured[np.argsort(-std[unmeasured])[:BATCH]]
        else:
            score = std[unmeasured].copy(); cand = unmeasured.copy(); pick = []
            for _ in range(BATCH):
                k = int(np.argmax(score)); pick.append(cand[k])
                dist = np.sqrt(((Xall[cand]-Xall[cand[k]])**2).sum(-1))
                score = score * (1 - np.exp(-(dist/0.05)**2)); score[k] = -1
            pick = np.array(pick)
        measured.extend(pick.tolist())
    yobs = yall[measured] + rng.normal(0, sigma, len(measured))
    mu, std = fit_predict(Xall[measured], yobs, Xall)
    return metrics(mu, yall, thr)

if __name__ == "__main__":
    t0 = time.time(); out = {}
    jobs = [(n, s, seed) for n in ["retina", "microaneurysms"]
            for s in ["random", "grid", "uncertainty", "uncertainty_diverse"]
            for seed in range(3)]
    with Pool(4) as p:
        for name, strat, seed, res in p.imap_unordered(job, jobs):
            out.setdefault(name, {}).setdefault(strat, {})[str(seed)] = res
            print(name, strat, seed, "256:", round(res["256"]["rmse"], 4),
                  f"{time.time()-t0:.0f}s", flush=True)
    # stopping rule: targets per image chosen as predicted-RMSE levels
    stop = {}
    for name, loader, targets in [("cell", lambda: load_grid("cell"), [0.05, 0.04, 0.03]),
                                  ("ihc", lambda: load_grid("ihc"), [0.15, 0.12, 0.10]),
                                  ("retina", lambda: load_extra("retina"), [0.08, 0.06, 0.05])]:
        img = loader(); stop[name] = {}
        for tgt in targets:
            rows = []
            for seed in range(3):
                tr = stopping(img, seed, tgt)
                rows.append(tr[-1])
            stop[name][str(tgt)] = rows
            print("stop", name, tgt, [(r["n"], round(r["actual_rmse"],4)) for r in rows], flush=True)
    out["stopping"] = stop
    # noise robustness on cell at 256 points
    img = load_grid("cell"); noise = {}
    for sigma in [0.02, 0.05]:
        noise[str(sigma)] = {}
        for strat in ["random", "uncertainty", "uncertainty_diverse"]:
            ms = [noisy(img, strat, seed, sigma) for seed in range(3)]
            noise[str(sigma)][strat] = {"rmse_mean": float(np.mean([m["rmse"] for m in ms])),
                                        "f1_mean": float(np.mean([m["f1"] for m in ms]))}
            print("noise", sigma, strat, noise[str(sigma)][strat], flush=True)
    out["noise_cell_256"] = noise
    json.dump(out, open("addendum_results.json", "w"), indent=1)
    print("done", round(time.time()-t0), "s")
