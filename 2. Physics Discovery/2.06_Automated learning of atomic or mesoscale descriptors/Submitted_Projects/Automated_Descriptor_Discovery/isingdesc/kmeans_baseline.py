"""The notebook's learned baseline: k-means codebook on 3x3-site image windows.

Window extraction reproduces pycroscopy.image.ImageWindowing with
window_size = 3 * pitch, window_step = pitch, mode='image' (a strided sliding window),
so pycroscopy/sidpy are not required.  Per-window standardisation, a global
StandardScaler and KMeans(n_init=30) exactly as in the notebook.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def extract_windows(image, pitch=8, neighborhood_atoms=3):
    win = neighborhood_atoms * pitch
    return sliding_window_view(np.asarray(image, np.float32), (win, win))[::pitch, ::pitch]


def windows_to_matrix(windows):
    X = windows.reshape(windows.shape[0] * windows.shape[1], -1).astype(float)
    X = X - X.mean(axis=1, keepdims=True)
    return X / (X.std(axis=1, keepdims=True) + 1e-9)


class KMeansCodebook:
    def __init__(self, n_codewords=12, pitch=8, random_state=0, n_init=30):
        self.k, self.pitch, self.random_state, self.n_init = n_codewords, pitch, random_state, n_init
        self.n_bins = n_codewords
        self.name = f'k-means windows ({n_codewords})'

    def fit(self, image):
        X = windows_to_matrix(extract_windows(image, self.pitch))
        self.scaler_ = StandardScaler().fit(X)
        self.km_ = KMeans(self.k, n_init=self.n_init, random_state=self.random_state).fit(self.scaler_.transform(X))
        return self

    def histogram(self, image):
        X = self.scaler_.transform(windows_to_matrix(extract_windows(image, self.pitch)))
        h = np.bincount(self.km_.predict(X), minlength=self.k).astype(float)
        return h / h.sum()
