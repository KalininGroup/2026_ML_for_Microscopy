from pathlib import Path
import numpy as np
from scipy.special import expit, logsumexp
from functools import lru_cache
from .bands import bands

P = Path(__file__).parent


@lru_cache
def weights(seed):
    with np.load(P / f"net{seed}.npz") as f:
        return dict(f)


def advance(x, h, w):
    x = np.clip((x - w["mean"]) / w["scale"], -6, 6)
    u = np.tanh(x @ w["embed.weight"].T + w["embed.bias"])
    a, b, c = np.split(u @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"], 3, -1)
    d, e, f = np.split(h @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"], 3, -1)
    z = expit(b + e)
    h = z * h + (1 - z) * np.tanh(c + expit(a + d) * f)
    return h, h @ w["out.weight"].T + w["out.bias"]


def predict(X, seeds):
    m = X[:, :6].mean(1)
    scale = 0.002 + X[:, :6].std(1)
    logits = []
    for seed in seeds:
        h = np.zeros((len(X), 64), dtype="f")
        y = []
        for x in X[:, 6:].transpose(1, 0, 2):
            h, v = advance(
                np.column_stack([np.arcsinh((x - m) / scale), x]), h, weights(seed)
            )
            y.append(v)
        logits.append(np.stack(y, 1))
    return np.stack(logits)
