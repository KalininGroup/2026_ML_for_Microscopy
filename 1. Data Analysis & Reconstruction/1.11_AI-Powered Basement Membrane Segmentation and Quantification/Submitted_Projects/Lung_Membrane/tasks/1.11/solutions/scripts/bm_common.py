"""1.11 shared pieces, copied from scripts/bm_unet_cv.py so every method uses the SAME data, folds and scorer.
load(): plain .TIF top 2048 rows (no annotation tint) + mask from .nxs event2.
folds: np.random.default_rng(0).permutation(9), perm[i::3]. dice_iou: full-res 2048x2048, membrane class."""
import glob, os, json, logging, warnings
import numpy as np, h5py, tifffile

warnings.filterwarnings("ignore"); logging.getLogger("tifffile").setLevel(logging.CRITICAL)


def load(D):
    out = []
    for nx in sorted(glob.glob(os.path.join(D, "*_Basall*.nxs"))):
        n = os.path.basename(nx).split("_")[2]
        with h5py.File(nx, "r") as h:
            m = h["entry1/measurement/event2/image1/image_2d/real"][()] > 0
        t = tifffile.imread(os.path.join(D, f"Os80_IIb_{n}.TIF"))
        t = (t if t.ndim == 2 else t[..., 0])[: m.shape[0], : m.shape[1]].astype(np.float32) / 255.0
        out.append((n, t, m))
    return out


def folds(n=9):
    perm = np.random.default_rng(0).permutation(n)
    return [perm[i::3] for i in range(3)]


def dice_iou(p, g):
    tp = float((p & g).sum()); fp = float((p & ~g).sum()); fn = float((~p & g).sum())
    return (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0, tp / (tp + fp + fn) if tp + fp + fn else 1.0)


def down(x, ds=2):
    H, W = x.shape
    return x.reshape(H // ds, ds, W // ds, ds).mean((1, 3))


def log_result(task, method_id, metric, baseline, new, cmd, seed, runtime_s, extra=None):
    row = {"task": task, "method_id": method_id, "metric": metric, "baseline": round(float(baseline), 4), "new": round(float(new), 4),
           "delta": round(float(new) - float(baseline), 4), "cmd": cmd, "seed": seed, "runtime_s": round(runtime_s, 1),
           "agent": "P9", "machine": "laptop"}
    if extra: row.update(extra)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "swarm", "results.jsonl"))
    with open(root, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("LOGGED", json.dumps(row))
