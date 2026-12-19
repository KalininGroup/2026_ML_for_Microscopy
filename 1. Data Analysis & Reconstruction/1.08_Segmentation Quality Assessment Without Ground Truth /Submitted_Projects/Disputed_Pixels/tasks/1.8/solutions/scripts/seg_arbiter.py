"""Label-free consensus arbiter (shared by the 2D lamella and 3D slice-wise runs).
For one image and K candidate label maps: train a pixel classifier on pixels where all candidates agree
(image features only: multi-scale filters, optionally DINOv2 patch features), predict class probabilities on the
disputed pixels, and score each candidate by how well its labels on the disputed pixels match the image evidence.
No ground truth is used anywhere in this module."""
import numpy as np
from scipy import ndimage as ndi
import lightgbm as lgb


def filter_stack(img):
    """img float32 in [0,1] -> (H, W, F) multi-scale features (ilastik-style)."""
    fs = [img]
    for s in (1, 2, 4):
        g = ndi.gaussian_filter(img, s)
        fs += [g, np.hypot(ndi.sobel(g, 0), ndi.sobel(g, 1)), ndi.gaussian_laplace(img, s),
               ndi.gaussian_filter(img * img, s) - g * g]
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fs += [yy / h, xx / w]
    return np.stack(fs, -1).astype(np.float32)


def arbitrate(feat, labs, n_classes, rng, n_train=20000, extra=None):
    """feat (H,W,F); labs list of (H,W) int maps. Returns per-candidate scores and the prob map on disputed px."""
    L = np.stack(labs)
    agree = np.all(L == L[0], 0)
    disputed = ~agree
    if disputed.sum() == 0:
        return [dict(arb_logp=0.0, arb_acc=1.0, n_disputed=0) for _ in labs], None, disputed
    # training pixels: consensus pixels, half of them near the disputed zone (where it matters)
    near = ndi.binary_dilation(disputed, iterations=15) & agree
    idx_near, idx_far = np.flatnonzero(near), np.flatnonzero(agree & ~near)
    pick = np.concatenate([rng.choice(idx_near, min(len(idx_near), n_train // 2), replace=False),
                           rng.choice(idx_far, min(len(idx_far), n_train // 2), replace=False)])
    Xf = feat.reshape(-1, feat.shape[-1])
    y = L[0].ravel()[pick]
    present = np.unique(y)
    clf = lgb.LGBMClassifier(n_estimators=40, learning_rate=0.2, num_leaves=15, min_child_samples=20,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=1, verbose=-1)
    if len(present) < 2:
        return [dict(arb_logp=0.0, arb_acc=float((l[disputed] == present[0]).mean()), n_disputed=int(disputed.sum()))
                for l in labs], None, disputed
    clf.fit(Xf[pick], y)
    di = np.flatnonzero(disputed.ravel())
    p = np.full((len(di), n_classes), 1e-4, np.float32)
    p[:, clf.classes_] = np.clip(clf.predict_proba(Xf[di]), 1e-4, 1)
    out = []
    for l in labs:
        ld = l.ravel()[di]
        pl = p[np.arange(len(di)), ld]
        out.append(dict(arb_logp=float(np.log(pl).mean()), arb_acc=float((p.argmax(1) == ld).mean()),
                        n_disputed=int(len(di))))
    return out, (di, p), disputed
