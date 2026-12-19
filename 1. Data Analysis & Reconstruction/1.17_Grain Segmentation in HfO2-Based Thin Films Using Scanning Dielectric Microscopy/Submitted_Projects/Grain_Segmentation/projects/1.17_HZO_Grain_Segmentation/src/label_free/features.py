"""DINOv2 feature post-processing for S3/S4: PCA and k-means are FITTED ON DEVELOPMENT DATA ONLY (synthetic development seeds for the
synthetic benchmark; the fold's development fields for real data) and then applied unchanged to evaluation images."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "phase5" / "dino770"


def load(group, key):
    return np.load(CACHE / group / f"{key}.npy").astype(np.float32)


class FeatureModel:
    def __init__(self, n_pca=16, k=6, seed=0):
        self.n_pca, self.k, self.seed = n_pca, k, seed

    def fit(self, feature_maps):
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        X = np.concatenate([f.reshape(-1, f.shape[-1]) for f in feature_maps])
        rng = np.random.default_rng(self.seed)
        X = X[rng.permutation(len(X))[:60000]]
        self.pca = PCA(self.n_pca, random_state=self.seed).fit(X)
        Z = self.pca.transform(X)
        self.zstd = Z.std(0) + 1e-6
        self.kmeans = {k: KMeans(k, n_init=4, random_state=self.seed).fit(Z / self.zstd) for k in sorted({self.k, 4, 8})}
        return self

    def dense(self, fmap, size=256):
        """PCA-projected features upsampled (bilinear) to the 256 px image grid; standardised by development std."""
        z = self.pca.transform(fmap.reshape(-1, fmap.shape[-1])).reshape(*fmap.shape[:2], -1) / self.zstd
        return cv2.resize(z.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)

    def clusters(self, fmap, k=None):
        z = self.dense(fmap)
        km = self.kmeans[k or self.k]
        return km.predict(z.reshape(-1, z.shape[-1])).reshape(z.shape[:2])

    def gradient(self, fmap):
        z = self.dense(fmap)
        g = np.sqrt(sum(ndi.sobel(z[..., i], 0) ** 2 + ndi.sobel(z[..., i], 1) ** 2 for i in range(z.shape[-1])))
        return g / (np.percentile(g, 99) + 1e-9)
