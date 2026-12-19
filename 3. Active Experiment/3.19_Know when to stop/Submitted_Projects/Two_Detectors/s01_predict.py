# Cross-fitted carbide predictions for every region and every combination of views.
# A gradient-boosted pixel classifier on multiscale texture features (the reference masks were
# made with WEKA-style trainable segmentation, which uses the same kind of features).
# Outer loop: one specimen held out. Inner loop: the two training specimens predict each other,
# so the reliability model is trained on honest out-of-specimen errors only.
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

# --- settings ---
DATA = "data/processed"
OUT = "results/predictions.json"
CACHE = "results/features.npz"
SIZE = 512             # features are computed on a 2x binned image
OUT_SIZE = 256         # and kept on a 4x binned grid
SCALES = [1, 2, 4, 8, 16, 32]
HF_SCALES = [4, 8, 16, 32, 64]
N_PIX_PER_ROI = 12000  # training pixels drawn per region and view combination
SMOOTH = 2.0           # probability map smoothing on the 256 grid (labels are smooth)
SEED = 19
VIEWS = ["bse_low", "se_low", "bse_high", "se_high"]
COMBOS = {
    "bse_low": ["bse_low"],
    "bse_low+se_low": ["bse_low", "se_low"],
    "bse_low+bse_high": ["bse_low", "bse_high"],
    "bse_low+se_low+bse_high": ["bse_low", "se_low", "bse_high"],
    "all": ["bse_low", "se_low", "bse_high", "se_high"],
    "se_low": ["se_low"],
    "bse_high": ["bse_high"],
}
HGB = {"max_iter": 200, "learning_rate": 0.08, "max_leaf_nodes": 31, "l2_regularization": 1.0}

os.makedirs("results", exist_ok=True)
regions = json.load(open(DATA + "/index.json"))["regions"]
rois = [r["roi"] for r in regions]
spec_of = {r["roi"]: r["specimen"] for r in regions}
specimens = sorted(set(spec_of.values()))
k = SIZE // OUT_SIZE

# --- features (image-only, per image normalization) ---
t0 = time.time()
if os.path.exists(CACHE):
    z = np.load(CACHE)
    feats = {key: z[key] for key in z.files if not key.startswith("label__")}
    labels = {roi: z["label__" + roi] for roi in rois}
else:
    feats = {}
    labels = {}
    for roi in rois:
        lab = np.load(DATA + "/labels/" + roi + ".npy").astype(np.float32)
        f = lab.shape[0] // OUT_SIZE
        labels[roi] = lab.reshape(OUT_SIZE, f, OUT_SIZE, f).mean((1, 3)).astype(np.float32)
        for view in VIEWS:
            a = np.load(DATA + "/images/" + roi + "__" + view + ".npy").astype(np.float32)
            lo, hi = np.percentile(a, [1, 99])
            a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
            b = a.shape[0] // SIZE
            a = a.reshape(SIZE, b, SIZE, b).mean((1, 3))
            stack = []
            for s in SCALES:
                g = ndi.gaussian_filter(a, s)
                stack.append(g)
                stack.append(np.sqrt(np.maximum(ndi.gaussian_filter(a * a, s) - g * g, 0)))
                stack.append(ndi.gaussian_gradient_magnitude(a, s))
                stack.append(ndi.gaussian_laplace(a, s))
            hf = np.abs(a - ndi.gaussian_filter(a, 1))
            for s in HF_SCALES:
                stack.append(ndi.gaussian_filter(hf, s))
            st = np.stack(stack, -1)
            st = st.reshape(OUT_SIZE, k, OUT_SIZE, k, -1).mean((1, 3))
            feats[roi + "__" + view] = st.reshape(-1, st.shape[-1]).astype(np.float32)
    save = dict(feats)
    for roi in rois:
        save["label__" + roi] = labels[roi]
    np.savez(CACHE, **save)
print("features ready %.0f s" % (time.time() - t0), flush=True)

# --- one fit-and-predict job list: (outer held-out specimen, inner held-out specimen or None) ---
rng = np.random.default_rng(SEED)
jobs = []
for outer in specimens:
    jobs.append((outer, None))
    for inner in specimens:
        if inner != outer:
            jobs.append((outer, inner))

preds = {}
maps = {}             # held-out probability maps of the BSE-low + SE-low model, for figures
for (outer, inner) in jobs:
    if inner is None:
        train = [r for r in rois if spec_of[r] != outer]
        test = [r for r in rois if spec_of[r] == outer]
    else:
        train = [r for r in rois if spec_of[r] not in (outer, inner)]
        test = [r for r in rois if spec_of[r] == inner]
    for cname, cviews in COMBOS.items():
        xs = []
        ys = []
        for roi in train:
            x = np.concatenate([feats[roi + "__" + v] for v in cviews], 1)
            y = labels[roi].ravel() > 0.5
            sel = rng.choice(len(x), N_PIX_PER_ROI, replace=False)
            xs.append(x[sel])
            ys.append(y[sel])
        model = HistGradientBoostingClassifier(random_state=SEED, **HGB)
        model.fit(np.concatenate(xs), np.concatenate(ys))
        for roi in test:
            x = np.concatenate([feats[roi + "__" + v] for v in cviews], 1)
            p = model.predict_proba(x)[:, 1].reshape(OUT_SIZE, OUT_SIZE)
            p = ndi.gaussian_filter(p, SMOOTH)
            hard = p > 0.5
            truth = labels[roi] > 0.5
            inter = np.count_nonzero(hard & truth)
            union = max(np.count_nonzero(hard | truth), 1)
            key = "%s|%s|%s|%s" % (outer, inner or "-", cname, roi)
            if inner is None and cname in ("bse_low+se_low", "bse_low", "se_low"):
                maps[cname + "__" + roi] = p.astype(np.float16)
            preds[key] = {
                "fraction": float(hard.mean()),
                "soft_fraction": float(p.mean()),
                "ambiguous": float(np.mean((p > 0.2) & (p < 0.8))),
                "entropy": float(np.mean(-p * np.log(p + 1e-9) - (1 - p) * np.log(1 - p + 1e-9))),
                "truth": float(truth.mean()),
                "iou": float(inter / union),
            }
    print("done", outer, inner, "%.0f s" % (time.time() - t0), flush=True)

json.dump(preds, open(OUT, "w"), indent=0)
np.savez_compressed("results/heldout_maps.npz", **maps)
print("wrote", OUT, len(preds), "predictions")
