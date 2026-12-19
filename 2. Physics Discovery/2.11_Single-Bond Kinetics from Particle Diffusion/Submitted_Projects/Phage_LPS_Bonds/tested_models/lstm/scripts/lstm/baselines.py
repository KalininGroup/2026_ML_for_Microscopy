"""Phase 1 baselines, both evaluated with LOOV (leave-one-movie-out).

HeuristicBaseline: median filter of local diffusion + D->k mapping learned from
    the training movies (median of D_s per k). This is the heuristic baseline of
    pipeline_211, re-learned per fold.
LogisticBaseline: multinomial logistic regression (torch) over the per-position
    features. This is the "learned but linear" reference against which the LSTM
    is measured.
"""

import numpy as np
import polars as pl


class HeuristicBaseline:
    """Maps smoothed diffusion to the nearest k according to the train D(k) curve."""

    def fit(self, feats: pl.DataFrame) -> "HeuristicBaseline":
        self.dk: dict[int, float] = {}
        for k in sorted(feats["bonds"].unique().to_list()):
            self.dk[int(k)] = float(feats.filter(pl.col("bonds") == k)["D_s"].median())
        self.ks = sorted(self.dk)
        self.median_D = float(feats["D_s"].median())
        return self

    def predict(self, feats: pl.DataFrame) -> np.ndarray:
        D = feats["D_s"].to_numpy().astype(np.float64)
        D = np.where(np.isnan(D), self.median_D, D)  # short tracks -> default k
        Dk = np.array([self.dk[k] for k in self.ks])
        idx = np.abs(D[:, None] - Dk[None, :]).argmin(axis=1)
        return np.array(self.ks)[idx]


class LogisticBaseline:
    """Multinomial logistic regression over per-position features (torch)."""

    def __init__(self, epochs: int = 40, lr: float = 1e-2, seed: int = 0) -> None:
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def fit(self, feats: pl.DataFrame) -> "LogisticBaseline":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        X = feats.select(["D_s", "v", "msd1", "msd2"]).to_numpy().astype(np.float32)
        y = feats["bonds"].to_numpy().astype(np.int64) - 1  # classes 0..N-1
        self.n_classes = int(y.max()) + 1
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd)
        yt = torch.tensor(y)
        self.model = nn.Linear(X.shape[1], self.n_classes)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss = nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss(self.model(Z), yt).backward()
            opt.step()
        return self

    def predict(self, feats: pl.DataFrame) -> np.ndarray:
        import torch

        X = feats.select(["D_s", "v", "msd1", "msd2"]).to_numpy().astype(np.float32)
        Z = torch.tensor((X - self.mu) / self.sd)
        with torch.no_grad():
            return self.model(Z).argmax(dim=1).numpy() + 1
