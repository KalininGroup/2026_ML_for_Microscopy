"""OPTIONAL. Train a pixel classifier and a small U-Net on the hand labels and score them next to the main method.

Usage:  python optional/train_lamella_models.py labels/lamella_labels.json output_folder [scan1.nhf scan2.nhf ...]
Needs:  the main packages, plus torch for the U-Net (skipped if torch is missing)

Result on the first six labelled patches: no better than the FFT + Sato confidence, so the main script does not
use these models. Worth running again once many more patches are labelled.

The scans may be left out when output_folder/cache already holds their maps.
Scoring is leave-one-scan-out. Ignored: pixels marked unsure or stiff domain, and the unclassified ring around
stiff domains, where none of the methods makes a call.

Output: scores.csv, held_out_patches.png, lamellae_all_methods.png, predictions_<scan>.npz
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.filters import sato
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

import calibrate_confidence as C
import segment_wavemode as S
from calibrate_confidence import read_labels

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None

N = S.N
MARGIN = 16            # context given to the U-Net around each labelled patch (pixels)
STEPS = 300            # U-Net training steps
TOLERANCE_PX = 1       # a hand-drawn line may be off by this much and still count as a match
LAMELLA, STIFF, UNSURE = 1, 2, 3


# ---- Inputs --------------------------------------------------------------------------------------
def load_scan(maps):
    """Everything the methods need for one scan."""
    r = S.segment_maps(maps)
    if r["confidence"] is None or r["pixel_nm"] > 20:
        raise SystemExit("These models expect the 5 µm scans (about 10 nm pixels).")
    mask = r["mask"]
    flat = lambda a, s=12: S.inpaint(S.fill(a), mask) - gaussian_filter(S.inpaint(S.fill(a), mask), s)
    # fixed scales, not per-scan ones: otherwise noise in the 106 degree scans is stretched to look like lamellae
    channels = dict(slope=flat(r["slope_clean"]) / 0.02, z=flat(maps["zin"]) / 5, topo=flat(maps["topo"]) / 3)
    return dict(u=r["slope_clean"], mask=mask, lamella=r["lamella"], response=r["fft"], sato=r["sato"], channels=channels, w=r["width"], h=r["height"])


def train_confidence(train, scans):
    """The main method, refitted without the held-out scan."""
    d = {k: np.concatenate([v[p["box"]][p["use"]] for p in train for v in [scans[p["scan"]][m]]]) for k, m in (("fft", "response"), ("sato", "sato"))}
    d["y"] = np.concatenate([(p["lab"] == LAMELLA)[p["use"]] for p in train])
    setting = C.fit(d, np.ones(len(d["y"]), bool))
    return lambda s: S.confidence_from(s["response"], s["sato"], setting)


# ---- Pixel classifier ----------------------------------------------------------------------------
def pixel_features(s):
    """Brightness, edges and ridges at several sizes, for each pixel."""
    out = [s["response"] / 0.01, s["sato"] / 0.01]
    for a in s["channels"].values():
        out += [gaussian_filter(a, q) for q in (0.7, 1.5, 3, 6)]
        for q in (1, 2, 3):
            out += list(hessian_matrix_eigvals(hessian_matrix(a, sigma=q, order="rc", use_gaussian_derivatives=False)) * q * q)
        out.append(sato(a, sigmas=[1.5], black_ridges=False))
    return np.stack(out, -1).astype(np.float32)


def train_forest(train, scans):
    X = np.concatenate([scans[p["scan"]]["features"][p["box"]][p["use"]] for p in train])
    y = np.concatenate([(p["lab"] == LAMELLA)[p["use"]] for p in train])
    model = RandomForestClassifier(300, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=0).fit(X, y)
    return lambda s: model.predict_proba(s["features"].reshape(N * N, -1))[:, 1].reshape(N, N)


# ---- Small U-Net ---------------------------------------------------------------------------------
def unet_input(s):
    return np.stack([*s["channels"].values(), s["response"] / 0.01]).astype(np.float32)


def build_unet(n_in, c=8):
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.d1, self.d2, self.d3 = block(n_in, c), block(c, 2 * c), block(2 * c, 4 * c)
            self.u2, self.u1 = block(6 * c, 2 * c), block(3 * c, c)
            self.drop, self.out = nn.Dropout2d(0.2), nn.Conv2d(c, 1, 1)

        def forward(self, x):
            up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
            a = self.d1(x)
            b = self.d2(F.max_pool2d(a, 2))
            z = self.drop(self.d3(F.max_pool2d(b, 2)))
            return self.out(self.u1(torch.cat([a, up(self.u2(torch.cat([b, up(z)], 1)))], 1)))[:, 0]
    return UNet()


def train_unet(train, scans, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y, W = [], [], []
    for p in train:
        n = p["lab"].shape[0]
        full = np.pad(scans[p["scan"]]["net"], ((0, 0), (MARGIN, MARGIN), (MARGIN, MARGIN)), mode="reflect")
        r, c = p["box"][0].start, p["box"][1].start
        X.append(full[:, r:r + n + 2 * MARGIN, c:c + n + 2 * MARGIN])
        Y.append(np.pad((p["lab"] == LAMELLA).astype(np.float32), MARGIN))
        W.append(np.pad(p["use"].astype(np.float32), MARGIN))            # the margin is context only, never scored
    X, Y, W = (torch.tensor(np.stack(a)) for a in (X, Y, W))
    net = build_unet(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=STEPS)
    net.train()
    for _ in range(STEPS):
        k, flip = int(rng.integers(4)), bool(rng.integers(2))             # a lamella is a lamella in any direction
        x, y, w = (torch.rot90(t, k, (-2, -1)) for t in (X, Y, W))
        if flip:
            x, y, w = (t.flip(-1) for t in (x, y, w))
        x = x * torch.empty(len(x), 1, 1, 1).uniform_(0.8, 1.25) + 0.1 * torch.randn_like(x)
        z = net(x)
        prob = torch.sigmoid(z)
        bce = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum() / w.sum()
        dice = 1 - (2 * (prob * y * w).sum() + 1) / ((prob * w).sum() + (y * w).sum() + 1)
        opt.zero_grad()
        (bce + dice).backward()
        opt.step()
        plan.step()
    net.eval()

    def predict(s):
        x = torch.tensor(s["net"])[None]
        with torch.no_grad():                                             # average over the 8 flips and rotations
            return np.mean([torch.sigmoid(torch.rot90(net(torch.rot90(v, k, (-2, -1))), -k, (-2, -1)))[0].numpy() if not f else
                            torch.sigmoid(torch.rot90(net(torch.rot90(v.flip(-1), k, (-2, -1))), -k, (-2, -1)).flip(-1))[0].numpy()
                            for v, f in ((x, False), (x, True)) for k in range(4)], axis=0)
    return predict


# ---- Scoring -------------------------------------------------------------------------------------
def counts(found, lab, use):
    """Pixels found, found correctly, labelled, and labelled-and-found, allowing a small offset."""
    true = (lab == LAMELLA) & use
    found = found & use
    near = lambda a: distance_transform_edt(~a) <= TOLERANCE_PX if a.any() else np.zeros_like(a)
    return np.array([found.sum(), (found & near(true)).sum(), true.sum(), (true & near(found)).sum()], float)


def summarise(c):
    precision, recall = c[1] / max(c[0], 1), c[3] / max(c[2], 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


# ---- Main ----------------------------------------------------------------------------------------
def main(label_file, out, paths):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    patches = read_labels(label_file)
    for p in paths:
        S.load_maps(p, "Forward", out / "cache")
    scans = {}
    for f in sorted((out / "cache").glob("*_forward.npz"), key=lambda f: f.stem.split("deg_")[-1]):
        maps = dict(np.load(f))
        if float(maps["width"]) / N < 0.02:                                # skips the 20 µm scans
            scans[f.stem.removesuffix("_forward")] = load_scan(maps)
    missing = {p["scan"] for p in patches} - set(scans)
    if missing:
        raise SystemExit("Maps missing for these labelled scans, add their .nhf files to the command:\n" + "\n".join(missing))
    for s in scans.values():
        s["features"], s["net"] = pixel_features(s), unet_input(s)
    for p in patches:
        p["use"] = (p["lab"] != UNSURE) & (p["lab"] != STIFF) & ~scans[p["scan"]]["mask"][p["box"]]
    groups = sorted({p["scan"] for p in patches})
    if len(groups) < 2 or not any((p["lab"] == LAMELLA).any() for p in patches):
        raise SystemExit("Need finished patches from at least two scans, with some lamellae marked.")

    trainers = {"FFT + Sato confidence": train_confidence, "Pixel classifier": train_forest}
    level = {"FFT + Sato confidence": S.LIKELY}                            # the others are cut at 0.5
    if torch is not None:
        trainers["Small U-Net"] = train_unet
    else:
        print("torch is not installed, so the U-Net is skipped")

    fixed = {"FFT response > 0.005": lambda s: (s["response"] > 0.005, s["response"])}
    result = {m: [] for m in [*fixed, *trainers]}                          # per patch: (found, response)
    for p in patches:
        for m, f in fixed.items():
            b, r = f(scans[p["scan"]])
            result[m].append((b[p["box"]], r[p["box"]]))
    for m, trainer in trainers.items():
        held = {}
        for g in groups:
            print(f"{m}: held-out scan {g.split('deg_')[-1]}", flush=True)
            train = [p for p in patches if p["scan"] != g]
            if any((p["lab"] == LAMELLA).any() for p in train):
                held[g] = trainer(train, scans)(scans[g])
            else:
                raise SystemExit(f"Without {g} no labelled lamellae are left to train on. Label patches from another scan.")
        result[m] = [(held[p["scan"]][p["box"]] > level.get(m, 0.5), held[p["scan"]][p["box"]]) for p in patches]

    rows, y = [], np.concatenate([(p["lab"] == LAMELLA)[p["use"]] for p in patches])
    for m, r in result.items():
        each = np.array([counts(b, p["lab"], p["use"]) for (b, _), p in zip(r, patches)])
        precision, recall, f1 = summarise(each.sum(0))
        # ranking score on exact pixels, independent of any cut-off
        ap = average_precision_score(y, np.concatenate([v[p["use"]] for (_, v), p in zip(r, patches)]))
        rows.append(dict(method=m, precision=precision, recall=recall, F1=f1, average_precision=ap,
                         **{f"F1 {p['id']}": summarise(c)[2] if c[2] else np.nan for c, p in zip(each, patches)},
                         **{f"false area % {p['id']}": 100 * (c[0] - c[1]) / p["use"].sum() for c, p in zip(each, patches)}))
        print(f"{m:28s} precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}  average precision {ap:.2f}")
    print(f"labelled lamella share of scored pixels: {100 * y.mean():.1f}%")
    with open(out / "scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, rows[0])
        wr.writeheader()
        wr.writerows({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    # ---- held-out patches: what each method found, against the labels ----
    lim = lambda a: dict(cmap="gray", vmin=np.percentile(a, 2), vmax=max(np.percentile(a, 98), np.percentile(a, 2) + 0.08))
    fig, ax = plt.subplots(len(patches), 2 + len(result), figsize=(3.3 * (2 + len(result)), 3.5 * len(patches)), layout="constrained", squeeze=False)
    for i, p in enumerate(patches):
        u, true = scans[p["scan"]]["u"][p["box"]], p["lab"] == LAMELLA
        for a in ax[i]:
            a.imshow(u, origin="lower", **lim(u))
            a.set(xticks=[], yticks=[])
        ax[i, 0].set_ylabel(p["scan"].split("LDPE_")[-1].split("deg")[0][:5] + " deg\n" + p["id"])
        ax[i, 1].imshow(np.ma.masked_where(~true, true * 1.0), origin="lower", cmap="autumn", alpha=.6, vmin=0, vmax=1.5)
        for a, (m, r) in zip(ax[i, 2:], result.items()):
            found = r[i][0] & p["use"]
            near = lambda q: distance_transform_edt(~q) <= TOLERANCE_PX if q.any() else np.zeros_like(q)
            rgb = np.zeros((*u.shape, 4))
            rgb[true & p["use"] & ~near(found)] = (0.95, 0.35, 0.75, .75)     # missed
            rgb[found & ~near(true)] = (0.25, 0.6, 1, .75)                    # extra
            rgb[found & near(true)] = (1, 0.7, 0, .75)                        # agrees
            a.imshow(rgb, origin="lower")
        for a, t in zip(ax[0], ["slope / k", "hand labels", *result]):
            a.set_title(t, fontsize=11)
    fig.suptitle("Held-out patches.  orange: matches the label   blue: extra   pink: missed", fontsize=13)
    fig.savefig(out / "held_out_patches.png", dpi=80)
    plt.close(fig)

    # ---- final models, trained on every finished patch, applied to whole scans ----
    final = {m: t(patches, scans) for m, t in trainers.items()}
    fig, ax = plt.subplots(len(scans), 1 + len(final), figsize=(6 * (1 + len(final)), 5.7 * len(scans)), layout="constrained", squeeze=False)
    for a, (name, s) in zip(ax, scans.items()):
        prob = {m: f(s) for m, f in final.items()}
        maps = {m: v > level.get(m, 0.5) for m, v in prob.items()}
        for b, (t, d) in zip(a, [("slope / k, drift removed", None), *maps.items()]):
            lo = np.percentile(s["u"][~s["mask"]], 1)
            b.imshow(s["u"], origin="lower", cmap="gray", extent=[0, s["w"], 0, s["h"]], vmin=lo, vmax=max(np.percentile(s["u"][~s["mask"]], 99), lo + .08))
            if d is not None:
                d = d & ~s["mask"]
                b.imshow(np.ma.masked_where(~d, d * 1.0), origin="lower", extent=[0, s["w"], 0, s["h"]], cmap="autumn", alpha=.6, vmin=0, vmax=1.5, interpolation="nearest")
                t += f"\n{100 * d.sum() / (~s['mask']).sum():.1f}% of matrix"
            b.set_title(t, fontsize=13)
        a[0].set_ylabel(name.split("LDPE_")[-1].split("deg")[0][:5] + " deg\ny (µm)", fontsize=13)
        np.savez_compressed(out / f"predictions_{name.split('deg_')[-1]}.npz", edge_or_stiff=s["mask"], **{k.replace(" ", "_"): v.astype(np.float32) for k, v in prob.items()})
    fig.savefig(out / "lamellae_all_methods.png", dpi=55)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
