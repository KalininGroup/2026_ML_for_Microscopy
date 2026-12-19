"""3.19: texture+intensity pixel classifier for carbide area fraction, leave-one-specimen-out.
Run from repo root with PYTHONPATH=cache/s319_kit/michack3-reliable-sem-main/src
Image-only inputs at test time; labels used only on training specimens."""
import numpy as np, sys, json
from scipy.ndimage import gaussian_filter, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from reliable_sem.core import Dataset, normalize, iou

DATA = "cache/s319_kit/michack3-reliable-sem-main/data/processed"
DS = 4  # block-downsample 1024 -> 256

def down(a, f=DS):
    n = a.shape[0] // f * f
    return a[:n, :n].reshape(n // f, f, n // f, f).mean((1, 3))

def feats(img):
    a = down(normalize(img)); F = []
    for s in (1, 2, 4, 8, 16):
        m = gaussian_filter(a, s); F.append(m)
        F.append(np.sqrt(np.maximum(gaussian_filter(a * a, s) - m * m, 0)))  # local std
    g = np.hypot(*np.gradient(gaussian_filter(a, 1)))
    for s in (2, 4, 8, 16):
        F.append(gaussian_filter(g, s))   # gradient energy (texture)
    F.append(a - a.mean())
    return np.stack(F, -1)

def sample(regions, D, views, n=3000, seed=0):
    r = np.random.default_rng(seed); X = []; y = []
    for g in regions:
        f = np.concatenate([feats(D.image(g["roi"], v)) for v in views], -1)
        lab = down(D.label(g["roi"]).astype(float)) > 0.5
        idx = r.choice(lab.size, n, replace=False)
        X.append(f.reshape(-1, f.shape[-1])[idx]); y.append(lab.ravel()[idx])
    return np.concatenate(X), np.concatenate(y)

def make_model(kind):
    if kind == "gbm": return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.08, random_state=0)
    return LogisticRegression(C=0.3, max_iter=500)

def predict_frac(model, img_by_view, views, soft=True):
    f = np.concatenate([feats(img_by_view[v]) for v in views], -1)
    p = model.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(f.shape[:2])
    return (p.mean() if soft else (p > .5).mean()), p

def loso(views=("bse_low",), kind="gbm", verbose=True):
    D = Dataset(DATA); rows = []
    for held, train, test in D.folds():
        X, y = sample(train, D, views); m = make_model(kind).fit(X, y)
        for g in test:
            truth = D.label(g["roi"]); fr, p = predict_frac(m, {v: D.image(g["roi"], v) for v in views}, views)
            mask = np.kron(p > .5, np.ones((DS, DS))).astype(bool)
            rows.append(dict(specimen=held, roi=g["roi"], truth=float(truth.mean()), pred=float(fr), iou=iou(mask, truth)))
    mae = {s: np.mean([abs(r["pred"] - r["truth"]) for r in rows if r["specimen"] == s]) * 100 for s in sorted({r["specimen"] for r in rows})}
    if verbose:
        print(views, kind, "MAE per specimen", {k: round(v, 2) for k, v in mae.items()}, "macro", round(np.mean(list(mae.values())), 2),
              "IoU", round(np.mean([r["iou"] for r in rows]), 3))
    return rows, mae

if __name__ == "__main__":
    for views in (("bse_low",), ("bse_high",), ("se_low",), ("bse_low", "se_low"), ("bse_high", "se_high")):
        for kind in ("logreg", "gbm"):
            loso(views, kind)
