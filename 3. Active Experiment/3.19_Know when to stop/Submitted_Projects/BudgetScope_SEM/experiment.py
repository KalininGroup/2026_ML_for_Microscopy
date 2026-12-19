"""Sparse scanning + human-review budget experiment on a real microscopy image.

Ground truth: scikit-image bundled `cell` image (real microscopy), block-averaged
to a grid of potential measurement points. We simulate measuring a subset of
points (sparse scan), reconstruct the full map with a Gaussian process, and
compare point-selection strategies at equal measurement budget. Then, at a
fixed scan budget, we simulate routing tiles to a human reviewer and compare
routing policies at equal human-review budget (accuracy per human fix).
All numbers printed are measured from this run; the only simulation is which
points are measured / which tiles a human corrects.
"""
import json, time
import numpy as np
from skimage import data
from skimage.filters import threshold_otsu
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

rng_global = np.random.default_rng(0)
GRID = 80
BUDGETS = [64, 128, 192, 256, 384, 512, 640, 800]
BATCH = 32

def load_grid(name="cell"):
    if name == "cell":
        im = data.cell().astype(float)
    elif name == "ihc":
        im = data.immunohistochemistry().astype(float).mean(axis=2)
    else:
        raise ValueError(name)
    h, w = im.shape
    # center crop to square, block-average to GRID x GRID
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    b = s // GRID
    im = im[:b * GRID, :b * GRID].reshape(GRID, b, GRID, b).mean(axis=(1, 3))
    im = (im - im.min()) / (im.max() - im.min())
    return im

def coords():
    ys, xs = np.mgrid[0:GRID, 0:GRID]
    return np.column_stack([xs.ravel() / GRID, ys.ravel() / GRID])

def fit_predict(X, y, Xall):
    kernel = ConstantKernel(1.0, "fixed") * RBF(length_scale=0.06, length_scale_bounds="fixed") \
        + WhiteKernel(noise_level=1e-4, noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True)
    gp.fit(X, y)
    mu, std = gp.predict(Xall, return_std=True)
    return mu, std

def metrics(mu, yall, thr):
    truth = (yall > thr); pred = (mu > thr)
    tp = int(np.sum(pred & truth)); fp = int(np.sum(pred & ~truth)); fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    recall = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return {"rmse": float(np.sqrt(np.mean((mu - yall) ** 2))),
            "acc": float(np.mean(pred == truth)), "f1": float(f1),
            "recall": float(recall), "balanced_acc": float((recall + spec) / 2)}

def run_strategy(img, strategy, seed):
    Xall = coords()
    yall = img.ravel()
    thr = threshold_otsu(img)
    truth = (yall > thr)
    rng = np.random.default_rng(seed)
    # initial seed points: jittered 8x8 grid (64 points), same for all strategies
    init = []
    for i in range(8):
        for j in range(8):
            init.append((i * 10 + rng.integers(0, 10)) * GRID + (j * 10 + rng.integers(0, 10)))
    measured = list(dict.fromkeys(init))
    results = {}
    snapshots = {}
    while len(measured) <= max(BUDGETS):
        mu, std = fit_predict(Xall[measured], yall[measured], Xall)
        if len(measured) in BUDGETS or any(abs(len(measured) - b) < BATCH for b in BUDGETS):
            for b in BUDGETS:
                if abs(len(measured) - b) < BATCH and b not in results:
                    results[b] = {"n": len(measured), **metrics(mu, yall, thr)}
                    snapshots[b] = (mu.copy(), np.array(measured))
        if len(measured) >= max(BUDGETS):
            break
        unmeasured = np.setdiff1d(np.arange(GRID * GRID), measured)
        if strategy == "random":
            pick = rng.choice(unmeasured, size=BATCH, replace=False)
        elif strategy == "grid":
            # farthest-point (maximin distance) sampling
            d = np.min(((Xall[unmeasured][:, None, :] - Xall[measured][None, :, :]) ** 2).sum(-1), axis=1)
            pick = []
            cand = unmeasured.copy(); dd = d.copy()
            for _ in range(BATCH):
                k = int(np.argmax(dd)); pick.append(cand[k])
                dd = np.minimum(dd, ((Xall[cand] - Xall[cand[k]]) ** 2).sum(-1))
                dd[k] = -1
            pick = np.array(pick)
        elif strategy == "uncertainty":
            pick = unmeasured[np.argsort(-std[unmeasured])[:BATCH]]
        elif strategy == "uncertainty_diverse":
            # greedy: uncertainty discounted by proximity to already-picked points
            score = std[unmeasured].copy(); cand = unmeasured.copy(); pick = []
            for _ in range(BATCH):
                k = int(np.argmax(score)); pick.append(cand[k])
                dist = np.sqrt(((Xall[cand] - Xall[cand[k]]) ** 2).sum(-1))
                score = score * (1 - np.exp(-(dist / 0.05) ** 2))
                score[k] = -1
            pick = np.array(pick)
        elif strategy == "oracle":
            err = np.abs(mu - yall)
            pick = unmeasured[np.argsort(-err[unmeasured])[:BATCH]]
        else:
            raise ValueError(strategy)
        measured.extend(pick.tolist())
    return results, snapshots

def human_review(img, mu, tile=8, seed=0):
    """Route tiles to a human who corrects them to ground truth.
    Returns accuracy vs number of human reviews for each routing policy."""
    thr = threshold_otsu(img)
    truth = (img > thr)
    pred = (mu.reshape(GRID, GRID) > thr)
    prob = 1 / (1 + np.exp(-(mu.reshape(GRID, GRID) - thr) / 0.03))
    tiles = [(i, j) for i in range(GRID // tile) for j in range(GRID // tile)]
    def tile_slice(t):
        return slice(t[0] * tile, (t[0] + 1) * tile), slice(t[1] * tile, (t[1] + 1) * tile)
    unc = {t: float(np.mean(1 - np.abs(prob[tile_slice(t)] - 0.5) * 2)) for t in tiles}
    err = {t: float(np.mean(pred[tile_slice(t)] != truth[tile_slice(t)])) for t in tiles}
    rng = np.random.default_rng(seed)
    orders = {
        "uncertainty": sorted(tiles, key=lambda t: -unc[t]),
        "oracle": sorted(tiles, key=lambda t: -err[t]),
        "random": [tiles[k] for k in rng.permutation(len(tiles))],
    }
    out = {}
    for name, order in orders.items():
        cur = pred.copy(); curve = [float(np.mean(cur == truth))]
        f1curve = [metrics(cur.astype(float).ravel() * 2 - 1, truth.astype(float).ravel() * 2 - 1, 0)["f1"]]
        for t in order:
            cur[tile_slice(t)] = truth[tile_slice(t)]
            curve.append(float(np.mean(cur == truth)))
            f1curve.append(metrics(cur.astype(float).ravel() * 2 - 1, truth.astype(float).ravel() * 2 - 1, 0)["f1"])
        out[name] = curve
        out[name + "_f1"] = f1curve
    return out

def main():
    t0 = time.time()
    strategies = ["random", "grid", "uncertainty", "uncertainty_diverse", "oracle"]
    seeds = [0, 1, 2]
    out = {"grid": GRID, "budgets": BUDGETS, "images": {}}
    snap_all = {}
    for image_name in ["cell", "ihc"]:
        img = load_grid(image_name)
        np.save(f"ground_truth_{image_name}.npy", img)
        thr = threshold_otsu(img)
        allres = {s: [] for s in strategies}
        snap_keep = {}
        for s in strategies:
            for seed in seeds:
                res, snaps = run_strategy(img, s, seed)
                allres[s].append(res)
                if seed == 0:
                    snap_keep[s] = snaps
                print(image_name, s, seed,
                      {b: (round(r["rmse"], 4), round(r["f1"], 3)) for b, r in sorted(res.items())},
                      f"{time.time()-t0:.0f}s", flush=True)
        summary = {}
        for s in strategies:
            summary[s] = {}
            for b in BUDGETS:
                rows = [r[b] for r in allres[s] if b in r]
                if rows:
                    summary[s][str(b)] = {
                        k + "_mean": float(np.mean([r[k] for r in rows])) for k in
                        ["rmse", "acc", "f1", "recall", "balanced_acc"]}
                    summary[s][str(b)].update({
                        k + "_sd": float(np.std([r[k] for r in rows])) for k in
                        ["rmse", "acc", "f1", "recall", "balanced_acc"]})
        mu256 = snap_keep["uncertainty_diverse"][256][0]
        hr = human_review(img, mu256, seed=0)
        for key in ["random", "random_f1"]:
            curves = [human_review(img, mu256, seed=k)[key] for k in range(20)]
            hr[key + "_mean"] = np.mean(curves, axis=0).tolist()
            hr[key + "_sd"] = np.std(curves, axis=0).tolist()
        for s, snaps in snap_keep.items():
            for b, v in snaps.items():
                snap_all[f"{image_name}_{s}_{b}"] = v[0]
                snap_all[f"{image_name}_{s}_{b}_pts"] = v[1]
        out["images"][image_name] = {
            "otsu_threshold": float(thr),
            "positive_fraction": float(np.mean(img > thr)),
            "summary": summary, "human_review": hr}
        for name in ["uncertainty", "oracle", "random_mean"]:
            c = hr[name]; f = hr[name + "_f1"] if name != "random_mean" else hr["random_f1_mean"]
            print(image_name, name, "acc@0,5,10,20,40:", [round(c[k], 4) for k in [0, 5, 10, 20, 40]],
                  "f1@0,5,10,20,40:", [round(f[k], 3) for k in [0, 5, 10, 20, 40]])
    np.savez("snapshots.npz", **snap_all)
    with open("results.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("done", round(time.time() - t0), "s")

if __name__ == "__main__":
    main()
