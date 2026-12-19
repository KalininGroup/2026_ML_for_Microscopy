"""1.21 frozen proxy benchmark: Otsu family (strongest matched control) vs train-fitted pixel classifier.
Reads ONLY proxy-training-0110 (144 train / 20 validation public training members). No test member exists here."""

import json, time, hashlib, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
import sys

D = sys.argv[1]
sp = json.load(open(D + "/split.json"))
TR, VA = sp["train"], sp["validation"]
assert len(TR) == 144 and len(VA) == 20 and not set(TR) & set(VA)
for n in TR + VA:
    for k in ("input/", "output/"):
        assert (
            hashlib.sha256(open(f"{D}/{k}{n}", "rb").read()).hexdigest()
            == sp["sha256"][k + n]
        ), n


def load(n):
    x = (
        np.asarray(Image.open(f"{D}/input/{n}").convert("L"))[:512, :512].astype(
            np.float32
        )
        / 255
    )
    m = np.asarray(Image.open(f"{D}/output/{n}").convert("RGB"))[:512, :512].astype(int)
    y = np.full(m.shape[:2], 255, np.uint8)
    y[np.abs(m - [62, 38, 168]).sum(-1) < 30] = 0
    y[np.abs(m - [20, 190, 184]).sum(-1) < 30] = 1
    return x, y


Xtr, Ytr = zip(*map(load, TR))
Xva, Yva = zip(*map(load, VA))


def otsu(x):
    h, e = np.histogram(x, 256, (0, 1))
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h)
    mu = np.cumsum(h * c)
    with np.errstate(all="ignore"):
        b = (mu[-1] * w - mu * w[-1]) ** 2 / (w * (w[-1] - w))
    return c[np.nanargmax(b)]


def metrics(P, Y):
    I = {}
    for c, nm in ((0, "ferrite"), (1, "martensite")):
        inter = sum(((p == c) & (y == c) & (y != 255)).sum() for p, y in zip(P, Y))
        uni = sum((((p == c) | (y == c)) & (y != 255)).sum() for p, y in zip(P, Y))
        I["iou_" + nm] = inter / uni
    fp = np.array([(p[y != 255] == 1).mean() for p, y in zip(P, Y)])
    ft = np.array([(y[y != 255] == 1).mean() for y in Y])
    per = [
        np.mean(
            [
                (
                    ((p == c) & (y == c) & (y != 255)).sum()
                    / max(1, (((p == c) | (y == c)) & (y != 255)).sum())
                )
                for c in (0, 1)
            ]
        )
        for p, y in zip(P, Y)
    ]
    return dict(
        miou=(I["iou_ferrite"] + I["iou_martensite"]) / 2,
        overlap_loss=1 - (I["iou_ferrite"] + I["iou_martensite"]) / 2,
        frac_mae_pp=float(np.abs(fp - ft).mean() * 100),
        per_image_miou=[float(v) for v in per],
        **I,
    )


# --- strongest matched control: per-image Otsu, Gaussian pre-smoothing sigma and polarity chosen on TRAIN only
def ctrl(X, s, pol):
    out = []
    for x in X:
        xs = ndi.gaussian_filter(x, s) if s else x
        out.append(((xs > otsu(xs)) == pol).astype(np.uint8))
    return out


grid = [(s, pol) for s in (0, 1, 2, 4) for pol in (True, False)]
trsc = {f"{s}-{pol}": metrics(ctrl(Xtr, s, pol), Ytr)["miou"] for s, pol in grid}
s0, p0 = max(grid, key=lambda g: trsc[f"{g[0]}-{g[1]}"])
plain_pol = max((True, False), key=lambda p: trsc[f"0-{p}"])
R = dict(control_train_grid=trsc, control_choice=dict(sigma=s0, polarity=p0))
R["control_plain_otsu_val"] = metrics(ctrl(Xva, 0, plain_pol), Yva)
R["control_val"] = metrics(ctrl(Xva, s0, p0), Yva)


# --- candidate: multiscale filter bank + gradient boosting, fitted on train pixels only
def feats(x):
    z = (x - x.mean()) / (x.std() + 1e-6)
    t = (otsu(x) - x.mean()) / (x.std() + 1e-6)
    F = [z, z - t]
    for s in (1, 2, 4, 8, 16):
        g = ndi.gaussian_filter(z, s)
        F += [
            g,
            g - ndi.gaussian_filter(z, 2 * s),
            ndi.gaussian_gradient_magnitude(z, s),
            np.sqrt(np.maximum(ndi.gaussian_filter(z * z, s) - g * g, 0)),
        ]
    return np.stack(F, -1).astype(np.float32)


rng = np.random.default_rng(0)
A, B = [], []
for x, y in zip(Xtr, Ytr):
    f = feats(x)
    k = np.flatnonzero(y.ravel() != 255)
    k = rng.choice(k, 3000, replace=False)
    A.append(f.reshape(-1, f.shape[-1])[k])
    B.append(y.ravel()[k])
t0 = time.time()
clf = HistGradientBoostingClassifier(
    max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0
).fit(np.concatenate(A), np.concatenate(B))
R["candidate_fit_s"] = time.time() - t0
P = [
    clf.predict(feats(x).reshape(-1, 22)).reshape(x.shape).astype(np.uint8) for x in Xva
]
R["candidate_val"] = metrics(P, Yva)
# --- paired falsifiable check (frozen before run): candidate must cut validation overlap loss to <= control/10 for the 10x claim;
# a plain win needs lower loss AND per-image wins on >= 15/20 AND frac MAE not worse.
cl, ca = R["control_val"]["overlap_loss"], R["candidate_val"]["overlap_loss"]
d = np.array(R["control_val"]["per_image_miou"]) - np.array(
    R["candidate_val"]["per_image_miou"]
)
bs = [rng.choice(d, d.size).mean() for _ in range(2000)]
R["check"] = dict(
    loss_ratio_control_over_candidate=cl / ca,
    ten_x=bool(ca <= cl / 10),
    per_image_wins=int((d < 0).sum()),
    mean_miou_gain=float(-d.mean()),
    gain_ci95=[float(-np.percentile(bs, 97.5)), float(-np.percentile(bs, 2.5))],
    frac_not_worse=bool(
        R["candidate_val"]["frac_mae_pp"] <= R["control_val"]["frac_mae_pp"]
    ),
    plain_win=bool(
        ca < cl
        and (d < 0).sum() >= 15
        and R["candidate_val"]["frac_mae_pp"] <= R["control_val"]["frac_mae_pp"]
    ),
)
print(json.dumps(R))
