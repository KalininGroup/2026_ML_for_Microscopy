"""Shared data, folds and scorer for 1.11. Fixed before any model was scored.
- Inputs: plain .TIF only. Every image is resampled to WORK nm/px from its own metadata pixel size.
- Folds: leave-one-GROUP-out. 11 and 17 show the same tissue (overlap.py, NCC 0.70), so they share a fold: 8 folds.
- Score at native mask resolution, per image, then averaged over the 9 images: Dice, clDice, and centre-line precision /
  recall with a 50 nm tolerance (mask width is brush width, so a pure pixel score is partly about the brush).
- Threshold for image i: best mean Dice over the images of the OTHER folds (never image i). Dice at a fixed 0.5 also reported."""
import json
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects
R = Path(__file__).resolve().parents[1]; B = R / "bm111"; WORK = 8.0
PAIRS = json.load(open(B / "pairs.json")); IDS = [p["id"][-2:] for p in PAIRS]
PX = {"05": 15.6100341, "11": 5.5103433, "17": 3.3770496, "26": 3.3770496, "28": 5.5103433, "38": 5.5103433,
      "39": 5.5103433, "44": 3.3770496, "46": 3.3770496}
FOLDS = [["05"], ["11", "17"], ["26"], ["28"], ["38"], ["39"], ["44"], ["46"]]
TS = np.round(np.arange(0.05, 0.96, 0.05), 2)

def load(i):
    z = np.load(B / f"cache/Os80_IIb_{i}.npz"); return z["img"], z["mask"]
def to_work(a, px, order=None):
    f = px / WORK; n = [int(round(s * f)) for s in a.shape[:2]]
    return cv2.resize(a.astype(np.float32), (n[1], n[0]), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
def norm(a):
    lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / (hi - lo + 1e-6), -0.2, 1.2).astype(np.float32)
def work_pair(i):
    im, m = load(i); return norm(to_work(im, PX[i])), (to_work(m, PX[i]) > 0.5)
def dice(p, g): return 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
def metrics(p, g, px):
    sp, sg = skeletonize(p), skeletonize(g); tol = 50 / px
    tp = (sp & g).sum() / max(sp.sum(), 1); ts = (sg & p).sum() / max(sg.sum(), 1)
    pr = (ndi.distance_transform_edt(~sg)[sp] <= tol).mean() if sp.any() else 0.
    rc = (ndi.distance_transform_edt(~sp)[sg] <= tol).mean() if sp.any() else 0.
    return dict(dice=float(dice(p, g)), cldice=float(2 * tp * ts / max(tp + ts, 1e-9)), prec50=float(pr), rec50=float(rc))
def evaluate(name, probs, clean_um=0.4):
    """probs: {id: work-scale probability}. Drops predicted pieces whose area is below clean_um x 80 nm."""
    D, P = {}, {}
    for i in IDS:
        _, g = load(i); pr = cv2.resize(probs[i].astype(np.float32), g.shape[::-1], interpolation=cv2.INTER_LINEAR); P[i] = (pr, g)
        mn = int(clean_um * 1000 * 80 / PX[i] ** 2)
        D[i] = [dice(remove_small_objects(pr > t, max_size=mn), g) for t in TS]
    per, half = {}, {}
    for f in FOLDS:
        oth = [i for i in IDS if i not in f]; t = float(TS[int(np.argmax(np.mean([D[i] for i in oth], 0)))])
        for i in f:
            pr, g = P[i]; mn = int(clean_um * 1000 * 80 / PX[i] ** 2)
            per[i] = dict(t=t, **metrics(remove_small_objects(pr > t, max_size=mn), g, PX[i])); half[i] = float(D[i][list(TS).index(0.5)])
    mean = {k: round(float(np.mean([per[i][k] for i in IDS])), 4) for k in ("dice", "cldice", "prec50", "rec50")}
    mean["dice_at_0.5"] = round(float(np.mean(list(half.values()))), 4)
    mean["dice_oracle_t"] = round(float(np.mean([max(D[i]) for i in IDS])), 4)
    (B / "out").mkdir(exist_ok=True); json.dump(dict(name=name, mean=mean, per=per), open(B / f"out/{name}.json", "w"), indent=1)
    np.savez_compressed(B / f"cache/prob_{name}.npz", **{i: probs[i].astype(np.float16) for i in IDS})
    print(name, mean, {i: round(per[i]["dice"], 3) for i in IDS}, flush=True); return mean
