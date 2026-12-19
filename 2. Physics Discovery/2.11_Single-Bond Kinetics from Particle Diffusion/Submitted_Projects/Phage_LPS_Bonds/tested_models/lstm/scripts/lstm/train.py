"""Compact training and prediction for Phase 2 (first LOOV sweep).

fit_model trains BondSeqModel with CrossEntropy over the windows; predict
returns the argmax class per position. Subsampling controls the compute of the
first sweep; early stopping and the full sweep come in later phases.
"""

import numpy as np
import torch
from torch import nn

from .config import ModelConfig, TrainConfig
from .model import BondSeqModel


def _device(name: str) -> torch.device:
    return torch.device(name if torch.cuda.is_available() else "cpu")


def fit_model(
    cfg: ModelConfig,
    tcfg: TrainConfig,
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
) -> BondSeqModel:
    torch.manual_seed(tcfg.seed)
    dev = _device("cuda")
    if len(X) > 150_000:
        idx = np.random.default_rng(tcfg.seed).choice(len(X), 150_000, replace=False)
        X, y = X[idx], y[idx]
    model = BondSeqModel(cfg, X.shape[2], n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    loss = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X).to(dev)
    Yt = torch.from_numpy(y).to(dev)
    model.train()
    for _ in range(tcfg.epochs):
        perm = torch.randperm(len(Xt))  # global RNG already seeded by manual_seed
        for start in range(0, len(Xt), tcfg.batch_size):
            idx = perm[start : start + tcfg.batch_size]
            opt.zero_grad()
            loss(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
    model.eval()
    return model


def predict(model: BondSeqModel, X: np.ndarray) -> np.ndarray:
    dev = _device("cuda")
    out = []
    with torch.no_grad():
        for start in range(0, len(X), 8192):
            xb = torch.from_numpy(X[start : start + 8192]).to(dev)
            out.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(out)
