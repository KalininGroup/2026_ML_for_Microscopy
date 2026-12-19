"""1.13 baseline: per-curve features -> GMM (BIC) and k-means (silhouette). REAL data (SBS-PS WaveMode NMA, nanosurf example file)."""
import time, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from nsdata import load
t0 = time.time()
D = load("Forward"); F = D["force_nN"]; d = D["dist_nm"]; n = D["n"]; nx, ny = D["nx"], D["ny"]
F = F - F[:, : n // 4].mean(1, keepdims=True)                      # baseline offset (first 25%, vendor default)
fmax = F.max(1); adh = -F.min(1)
width = (F > 0.5 * fmax[:, None]).sum(1).astype(float)             # contact duration in samples
diss = np.abs(np.trapezoid(F, d, axis=1))                          # hysteresis loop area, nN*nm
ipk = F.argmax(1)
slope = np.array([np.polyfit(d[i, max(ipk[i] - 10, 0): ipk[i] + 1], F[i, max(ipk[i] - 10, 0): ipk[i] + 1], 1)[0]
                  if ipk[i] >= 3 else np.nan for i in range(len(F))])
X = np.c_[fmax, adh, width, diss, slope]; names = ["fmax_nN", "adhesion_nN", "width_smp", "dissipation", "slope_nN_per_nm"]
ok = np.isfinite(X).all(1); print("curves", len(X), "finite", int(ok.sum()))
lo, hi = np.percentile(X[ok], [0.5, 99.5], axis=0); X = np.clip(X, lo, hi)   # tame outliers
Z = StandardScaler().fit_transform(X[ok])
print("k  GMM_BIC      KMeans_silhouette")
bic, sil = {}, {}
for k in range(1, 9):
    g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=0).fit(Z); bic[k] = g.bic(Z)
    if k >= 2:
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z); sil[k] = silhouette_score(Z, lab, sample_size=4000, random_state=0)
    print(k, f"{bic[k]:12.1f}", f"{sil.get(k, float('nan')):.4f}")
kb = min(bic, key=bic.get); ks = max(sil, key=sil.get)
print("k chosen by GMM BIC (argmin):", kb, "| k chosen by k-means silhouette (argmax):", ks)
def neigh(lab_img):
    return float(np.mean(np.r_[(lab_img[:, 1:] == lab_img[:, :-1]).ravel(), (lab_img[1:] == lab_img[:-1]).ravel()]))
rng = np.random.default_rng(0)
for k in sorted({2, ks, kb}):
    lab = np.full(len(X), -1); lab[ok] = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    img = lab.reshape(ny, nx); frac = np.bincount(lab[ok], minlength=k) / ok.sum()
    shuf = rng.permutation(lab).reshape(ny, nx)
    print(f"k={k}: area fractions {np.round(frac, 3)} | 4-neighbour label agreement {neigh(img):.3f} (shuffled-map chance {neigh(shuf):.3f})")
    if k == 2:
        for c in range(2): print("   cluster", c, "feature means:", dict(zip(names, np.round(X[lab == c].mean(0), 3))))
        np.save("seg_k2_labels.npy", img)
print(f"wall {time.time() - t0:.1f}s")
