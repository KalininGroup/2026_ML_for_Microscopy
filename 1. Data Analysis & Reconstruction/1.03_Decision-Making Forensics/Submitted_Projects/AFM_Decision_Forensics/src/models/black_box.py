"""Black-box baselines: gradient boosting and a CNN choice model on raw pixels, plus the cached CNN scores."""

import copy
from pathlib import Path
import os

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn
from torch.nn.functional import cross_entropy

from src.data.loading import PATCH, agent_image
from src.models.cache import CACHE_DIR, fingerprint
from src.models.choice import FitPredict

DEVICE = os.environ.get("MICROSCOPY_DEVICE", "cpu")  # CPU by default


def window_pixels(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The 20×20 Amplitude2 window of each candidate, shape (len(rows), 20, 20)."""
    image = agent_image()
    return np.stack([image[r : r + PATCH, c : c + PATCH] for r, c in zip(rows, cols)])


def pixel_components(rows: np.ndarray, cols: np.ndarray, n: int = 30) -> np.ndarray:
    """Raw pixels of each window, compressed by a PCA fitted on the distinct windows (labels unused)."""
    image = agent_image()

    def pixels(corners: np.ndarray) -> np.ndarray:
        return np.stack([image[r : r + PATCH, c : c + PATCH].ravel() for r, c in corners])

    corners = np.stack([rows, cols], axis=1)
    pca = PCA(n, random_state=0).fit(pixels(np.unique(corners, axis=0)))
    return pca.transform(pixels(corners))


def with_step_context(X: np.ndarray) -> np.ndarray:
    """Append every feature relative to its step's mean, so a per-candidate model sees the alternatives."""
    return np.concatenate([X, X - X.mean(axis=1, keepdims=True)], axis=2)


def boosting(X: np.ndarray, chosen: np.ndarray) -> FitPredict:
    """Gradient boosting that classifies each candidate as picked or not; the step's top score wins."""
    X = with_step_context(X)
    picked = np.zeros(X.shape[:2], dtype=bool)
    picked[np.arange(len(chosen)), chosen] = True

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3,
                                               min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        model.fit(X[train].reshape(-1, X.shape[2]), picked[train].ravel())
        return model.predict_proba(X[test].reshape(-1, X.shape[2]))[:, 1].reshape(len(test), -1)

    return fit_predict


class PatchScorer(nn.Module):
    """Scores one candidate from its pixels (and optionally its features). A 3×3 pooled map keeps
    coarse position, so 'structure in the centre' stays learnable."""

    def __init__(self, n_features: int = 0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(32 * 9 + n_features, 32), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, pixels: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """pixels (steps, candidates, 20, 20), features (steps, candidates, k) → scores (steps, candidates)."""
        steps, candidates = pixels.shape[:2]
        x = self.conv(pixels.reshape(-1, 1, PATCH, PATCH) - 0.33)
        x = torch.cat([x, features.reshape(steps * candidates, -1)], dim=1)
        return self.head(x).reshape(steps, candidates)


def train_scorer(pixels: torch.Tensor, features: torch.Tensor, chosen: torch.Tensor, seed: int,
                 max_epochs: int = 300, patience: int = 25) -> PatchScorer:
    """Trains a PatchScorer with a softmax loss; 20 % of the steps are held out for early stopping, 180° rotation augmentation."""
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    order = torch.randperm(len(chosen), generator=generator)
    held_out, fit = order[: len(chosen) // 5], order[len(chosen) // 5 :]
    model = PatchScorer(features.shape[2]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)

    best_loss, best_state, waited = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        rotate = torch.rand(len(fit), 1, 1, 1, generator=generator).to(DEVICE) < 0.5
        batch = torch.where(rotate, pixels[fit].flip(-1, -2), pixels[fit])
        optimizer.zero_grad()
        cross_entropy(model(batch, features[fit]), chosen[fit]).backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            loss = cross_entropy(model(pixels[held_out], features[held_out]), chosen[held_out]).item()
        if loss < best_loss:
            best_loss, best_state, waited = loss, copy.deepcopy(model.state_dict()), 0
        elif (waited := waited + 1) > patience:
            break
    model.load_state_dict(best_state)
    return model.eval()


def cnn(pixels: np.ndarray, features: np.ndarray, chosen: np.ndarray, seeds: int = 1) -> FitPredict:
    """Fit-predict function of the CNN choice model; scores are averaged over `seeds` networks.

    pixels: (steps, candidates, 20, 20); features: (steps, candidates, k), k ≥ 0."""
    pixels_t = torch.tensor(pixels, dtype=torch.float32, device=DEVICE)
    features_t = torch.tensor(features, dtype=torch.float32, device=DEVICE)
    chosen_t = torch.tensor(chosen, dtype=torch.long, device=DEVICE)

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        train_t, test_t = torch.as_tensor(train, device=DEVICE), torch.as_tensor(test, device=DEVICE)
        scores = []
        for seed in range(seeds):
            model = train_scorer(pixels_t[train_t], features_t[train_t], chosen_t[train_t], seed)
            with torch.no_grad():
                scores.append(torch.log_softmax(model(pixels_t[test_t], features_t[test_t]), dim=1))
        return torch.stack(scores).mean(0).cpu().numpy()

    return fit_predict


CNN_VERSION = "slim3-lr3e-3-p25-rot180"  # change when the CNN code changes, to invalidate the cache
CNN_SEEDS = 3


def cnn_cache_path(trace: str) -> Path:
    """Location of the cached out-of-fold CNN pixel scores of a trace."""
    return CACHE_DIR / f"cnn_pixels__{trace}__{fingerprint(CNN_VERSION, CNN_SEEDS, [])}.npy"


def load_cached_cnn(trace: str) -> np.ndarray | None:
    """Cached out-of-fold CNN pixel scores, shape (repeats, steps, candidates), or None if missing."""
    path = cnn_cache_path(trace)
    return np.load(path) if path.exists() else None
