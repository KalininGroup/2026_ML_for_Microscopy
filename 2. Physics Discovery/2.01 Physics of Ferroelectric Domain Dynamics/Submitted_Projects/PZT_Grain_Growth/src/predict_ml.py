"""Does the first frame carry information on where and when a pixel switches, beyond the walls' position?

Target: switching frame of each clear, initially unfavored HH pixel (never switched = n), as in the
TDGL pixel test. Inputs: only quantities measured in frame 0, before any switching:
  geometry    distance to the favored area within the grain and straight, distance to a boundary,
              grain, favored fraction around the pixel at 0.25 / 0.5 / 1 um
  topography  height after removing the 2 um background, at 1 and 4 pixels smoothing; slope and
              curvature (Laplacian) at 2 pixels
  response    signed and absolute PFM response at 1 and 4 pixels smoothing
  texture     coherence and direction (cos 2t, sin 2t) of the favored-domain stripes (structure tensor, 0.5 um)
Model: gradient-boosted trees (xgboost). Test: spatial block cross-validation, 5 folds, training pixels
near a test block left out; two splits: 2 um blocks with 0.3 um buffer (lenient) and 3.3 um blocks with
1 um buffer (strict). Score: rank correlation of predicted and measured switching frame in each test
fold, mean and range over folds (the correlation over all pixels together mixes the folds' levels).
Controls: the pixel coordinates alone (how much the split lets a model interpolate in space), and
smooth random fields in place of the texture inputs (same smoothing, no physical meaning).
Compared on the same folds: distance in grain and the TDGL models (model_grain.npz, seed 0), which
are not trained on pixels.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from load import PROCESSED
from model import Case, switching_frame
from microstructure_stats import series

BLOCK_UM, BUFFER_UM, FOLDS, THREADS = 2.0, 0.3, 5, 4


def features(c, r0, h0):
    px = c.px / 1000                                     # um
    fav0 = c.favored[0] & c.valid
    f = {}
    d = np.full(c.gb.shape, np.nan)
    for g in range(1, c.grain.max() + 1):
        q = c.grain == g
        d[q] = distance_transform_edt(~(fav0 & q))[q] if (fav0 & q).any() else 50 / px
    f["geometry"] = {
        "dist in grain": d * px,
        "dist straight": distance_transform_edt(~fav0) * px,
        "dist to boundary": distance_transform_edt(~c.gb) * px,
        "grain": c.grain.astype(float),
        **{f"favored around {s} um": gaussian_filter(fav0.astype(float), s / px) for s in (0.25, 0.5, 1.0)},
    }
    hp = h0 - gaussian_filter(h0, 2.0 / px)
    f["topography"] = {
        "height": gaussian_filter(hp, 1), "height smooth": gaussian_filter(hp, 4),
        "slope": gaussian_gradient_magnitude(h0, 2), "curvature": gaussian_laplace(h0, 2),
    }
    f["response"] = {
        "response": gaussian_filter(r0, 1), "response smooth": gaussian_filter(r0, 4),
        "|response|": gaussian_filter(np.abs(r0), 1), "|response| smooth": gaussian_filter(np.abs(r0), 4),
    }
    gy, gx = np.gradient(gaussian_filter(fav0.astype(float), 1))
    s = 0.5 / px
    jxx, jyy, jxy = gaussian_filter(gx * gx, s), gaussian_filter(gy * gy, s), gaussian_filter(gx * gy, s)
    lam = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    f["texture"] = {
        "stripe coherence": lam / (jxx + jyy + 1e-12),
        "stripe cos2t": (jxx - jyy) / (lam + 1e-12), "stripe sin2t": 2 * jxy / (lam + 1e-12),
    }
    return f


def folds(c):
    px = c.px / 1000
    ny, nx = c.gb.shape
    yy, xx = np.mgrid[:ny, :nx] * px
    block = (yy // BLOCK_UM).astype(int) * 100 + (xx // BLOCK_UM).astype(int)
    ids = np.unique(block)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(ids, rng.permutation(len(ids)) % FOLDS))
    return np.vectorize(fold_of.get)(block)


def cross_validate(X, y, fold, test_region_masks, e):
    pred = np.full(y.shape, np.nan)
    per = []
    for i, (test, near) in enumerate(test_region_masks):
        tr = ~near[e]
        te = test[e]
        m = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, n_jobs=THREADS, random_state=i)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        per.append(spearmanr(y[te], pred[te])[0])
    return pred, np.array(per)


def scores(y, pred, fold):
    per = np.array([spearmanr(y[fold == i], pred[fold == i])[0] for i in range(FOLDS)])
    return f"fold mean {per.mean():+.3f} ({per.min():+.3f} to {per.max():+.3f})   all pixels {spearmanr(y, pred)[0]:+.3f}"


def main():
    global BLOCK_UM, BUFFER_UM
    c = Case("HH")
    r, h, *_ = series("HH")
    n = len(c.bias)
    e = c.eligible
    px = c.px / 1000
    y = np.where(c.cls == 1, c.k, n)[e].astype(float)
    F = features(c, r[0], h[0])
    grp = {g: [v[e] for v in F[g].values()] for g in F}
    ny, nx = c.gb.shape
    yy, xx = np.mgrid[:ny, :nx] * px
    z = np.load(PROCESSED / "model_grain.npz")
    fixed = {"distance in grain": grp["geometry"][0]}
    for k, name in (("uni", "uniform field"), ("grn", "field per grain"), ("ngb", "per grain, no boundaries")):
        km = np.minimum(switching_frame(z[f"HH_{k}"], n), n)[e]
        fixed[f"TDGL {name}"] = np.where(km == 0, 1, km)
    rand = []
    for sd in range(3):
        rng = np.random.default_rng(10 + sd)
        rand.append([gaussian_filter(rng.standard_normal((ny, nx)), 0.5 / px)[e] for _ in range(3)])
    sets = [("coordinates only", [xx[e], yy[e]]),
            ("geometry", grp["geometry"]),
            ("geometry + topography", grp["geometry"] + grp["topography"]),
            ("geometry + response", grp["geometry"] + grp["response"]),
            ("geometry + texture", grp["geometry"] + grp["texture"]),
            *((f"geometry + random fields {sd}", grp["geometry"] + rand[sd]) for sd in range(3)),
            ("all inputs", sum(grp.values(), []))]
    print(f"\nHH: {e.sum()} pixels (clear, unfavored at the start), target = switching frame, never = {n}")
    out = {}
    for BLOCK_UM, BUFFER_UM in ((2.0, 0.3), (3.3, 1.0)):
        fold_map = folds(c)
        regions = [(fold_map == i, distance_transform_edt(fold_map != i) * px <= BUFFER_UM) for i in range(FOLDS)]
        fold = fold_map[e]
        share = np.mean([(~near[e]).mean() for _, near in regions])
        print(f"\n{BLOCK_UM} um blocks, {BUFFER_UM} um buffer (training share {share:.2f}); rank corr. with measured frame")
        print("  not trained on pixels:")
        for k, p in fixed.items():
            print(f"    {k:30s} {scores(y, p, fold)}")
        print("  gradient-boosted trees, out of fold:")
        for k, cols in sets:
            pred, _ = cross_validate(np.column_stack(cols), y, fold, regions, e)
            out[f"{BLOCK_UM}_{k}"] = pred
            print(f"    {k:30s} {scores(y, pred, fold)}")
    np.savez_compressed(PROCESSED / "predict_ml.npz", y=y, **out)
    print("saved predict_ml.npz")


if __name__ == "__main__":
    main()
