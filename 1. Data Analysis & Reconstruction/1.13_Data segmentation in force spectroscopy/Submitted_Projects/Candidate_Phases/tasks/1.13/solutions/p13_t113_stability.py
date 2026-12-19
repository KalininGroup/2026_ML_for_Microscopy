"""1.13 P13: material segmentation scored by cross-scan reproducibility.

The baseline (t113_segment.py) reports k-means silhouette, which is not comparable across feature spaces.
Here every labelling is scored three ways:
  sil_Z     silhouette in the baseline's own standardized 5-feature space Z (Forward), comparable to 0.5769
  ARI_fb    adjusted Rand index between the Forward map and an independently clustered Backward map
            (same pixels, separate scan direction; a real reproducibility check, no labels needed)
  nb_exc    4-neighbour label agreement minus the shuffled-map chance
Methods:
  base      t113 features -> KMeans (baseline)
  smooth    t113 features median-filtered 3x3 on the image grid -> KMeans (spatial prior)
  pod       first 8 POD/PCA scores of the raw baseline-corrected curves -> KMeans (data-driven features)
  pod+sm    POD scores median-filtered 3x3 -> KMeans
k is chosen per method by maximal ARI_fb (stability selection), reported alongside k=2..6.
Usage: .venv/bin/python p13_t113_stability.py
"""
import time, numpy as np
from scipy.ndimage import median_filter
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from nsdata import load

t0 = time.time()


def feats(D):  # verbatim feature definition from t113_segment.py
    F = D["force_nN"]; d = D["dist_nm"]; n = D["n"]
    F = F - F[:, : n // 4].mean(1, keepdims=True)
    fmax = F.max(1); adh = -F.min(1)
    width = (F > 0.5 * fmax[:, None]).sum(1).astype(float)
    diss = np.abs(np.trapezoid(F, d, axis=1))
    ipk = F.argmax(1)
    slope = np.array([np.polyfit(d[i, max(ipk[i] - 10, 0): ipk[i] + 1], F[i, max(ipk[i] - 10, 0): ipk[i] + 1], 1)[0]
                      if ipk[i] >= 3 else np.nan for i in range(len(F))])
    X = np.c_[fmax, adh, width, diss, slope]
    lo, hi = np.nanpercentile(X, [0.5, 99.5], axis=0)
    return np.clip(X, lo, hi), F


def smooth(X, ny, nx):
    return np.stack([median_filter(X[:, j].reshape(ny, nx), 3, mode="nearest").ravel() for j in range(X.shape[1])], 1)


def neigh(img):
    return float(np.mean(np.r_[(img[:, 1:] == img[:, :-1]).ravel(), (img[1:] == img[:-1]).ravel()]))


Df, Db = load("Forward"), load("Backward"); ny, nx = Df["ny"], Df["nx"]
Xf, Ff = feats(Df); Xb, Fb = feats(Db)
assert np.isfinite(Xf).all() and np.isfinite(Xb).all()
Zf = StandardScaler().fit_transform(Xf)          # the baseline's comparison space


def pod(F, r=8):
    G = F - F.mean(0)
    _, _, Vt = np.linalg.svd(G, full_matrices=False)
    return G @ Vt[:r].T, Vt[:r]


Pf, Vf = pod(Ff)
Pb = pod(Fb)[0]                                  # independent Backward basis (no Forward info); ARI is label-invariant
spaces = {
    "base": (Xf, Xb),
    "smooth": (smooth(Xf, ny, nx), smooth(Xb, ny, nx)),
    "pod": (Pf, Pb),
    "pod+sm": (smooth(Pf, ny, nx), smooth(Pb, ny, nx)),
}
rng = np.random.default_rng(0)
print("method   k  sil_Z   ARI_fb  nb_agree  nb_chance  nb_exc  area_fractions")
best = {}
for name, (A, B) in spaces.items():
    Za = StandardScaler().fit_transform(A); Zb = StandardScaler().fit_transform(B)
    for k in range(2, 7):
        la = KMeans(k, n_init=10, random_state=0).fit_predict(Za)
        lb = KMeans(k, n_init=10, random_state=0).fit_predict(Zb)
        sil = silhouette_score(Zf, la, sample_size=4000, random_state=0)
        ari = adjusted_rand_score(la, lb)
        img = la.reshape(ny, nx); nb = neigh(img); ch = neigh(rng.permutation(la).reshape(ny, nx))
        fr = np.sort(np.bincount(la, minlength=k) / len(la))[::-1]
        print(f"{name:7s} {k:2d}  {sil:.4f}  {ari:.4f}  {nb:.3f}     {ch:.3f}     {nb-ch:.3f}   {np.round(fr, 3)}")
        if ari > best.get(name, (-1,))[0]:
            best[name] = (ari, k, sil)
for name, (ari, k, sil) in best.items():
    print(f"stability-selected k for {name}: k={k} (ARI_fb={ari:.4f}, sil_Z={sil:.4f})")
print(f"wall {time.time()-t0:.1f}s")
