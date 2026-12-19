"""Frozen DINOv2-S/14 features and donor-balanced patch occupancy."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..files import check, checked
from ..starter import normalize

CONFIG = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
WEIGHTS = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


def descriptor(model_dir):
    """Four quadrants, each resized to 32 x 32 tokens, returned in image order."""
    import torch
    import torch.nn.functional as F
    from transformers import Dinov2Model

    checked(model_dir / "config.json", CONFIG)
    checked(model_dir / "model.safetensors", WEIGHTS)
    torch.manual_seed(319)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    net = Dinov2Model.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True
    ).eval()
    offset = torch.Tensor([0.485, 0.456, 0.406])[None, :, None, None]
    scale = torch.Tensor([0.229, 0.224, 0.225])[None, :, None, None]

    @torch.inference_mode()
    def features(image):
        nm = torch.as_tensor(normalize(image), dtype=torch.float32)
        cut = torch.stack(
            [nm[y : y + 512, x : x + 512] for y in (0, 512) for x in (0, 512)]
        )
        resized = F.interpolate(
            cut[:, None],
            (448, 448),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0, 1)
        result = net((resized - offset) / scale, output_hidden_states=True)
        a = F.layer_norm(result.hidden_states[9][:, 1:], [384])
        b = result.last_hidden_state[:, 1:]
        two = torch.cat([F.normalize(x, dim=2) for x in (a, b)], dim=2) / np.sqrt(2.0)
        patches = two.unflatten(1, (32, 32))
        rows = [torch.cat((patches[j], patches[j + 1]), dim=1) for j in (0, 2)]
        z = torch.cat(rows).flatten(0, 1).numpy()
        check(z.shape == (4096, 768) and np.isfinite(z).all(), "Bad token features")
        return z

    return features


def sampling(width):
    """The same seeded patch in each spatial cell for each field."""
    n = 64 // width
    draw = np.random.default_rng(319).integers(width**2, size=(n, n))
    y, x = np.indices(draw.shape)
    return (64 * (width * y + draw // width) + width * x + draw % width).ravel()


def regression(x, y):
    """Logistic loss with fractional targets and a free intercept."""
    centre = x.mean(axis=0, dtype=np.float64)
    x = x - centre

    def objective(beta):
        w = beta[:-1]
        f = x @ w + beta[-1]
        penalty = 0.00005 * np.dot(w, w)
        dx = (expit(f) - y) / y.size
        gradient = np.concatenate((x.T @ dx + 1e-4 * w, [dx.sum()]))
        return np.mean(np.logaddexp(f, 0) - y * f) + penalty, gradient

    fit = minimize(
        objective,
        np.zeros(len(centre) + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-11, "gtol": 1e-7},
    )
    check(fit.success, str(fit.message))
    coef = fit.x[:-1]
    return coef, fit.x[-1] - centre @ coef


def train(donors, held, features, labels):
    """Fit the fractional classifier and build a separate neighbour index for each donor."""
    names = sorted({r["specimen"] for r in donors})
    check(held not in names and len(names) == 2 and len(donors) == 8, "Wrong fold")
    bank = {s: [] for s in names}
    train_ids, search_ids = sampling(2), sampling(4)
    examples, targets = [], []
    for r in donors:
        roi = r["roi"]
        # The target for a patch is the annotated fraction of its 16 by 16 pixels.
        a = labels[roi].reshape(64, 16, 64, 16).mean(axis=(1, 3)).flatten()
        z = features[roi]
        examples.append(z[train_ids])
        targets.append(a[train_ids])
        bank[r["specimen"]].append((z[search_ids], a[search_ids]))
    w, intercept = regression(np.vstack(examples), np.hstack(targets))
    groups = []
    for specimen_examples in bank.values():
        u, v = zip(*specimen_examples)
        groups.append((np.vstack(u).T, np.hstack(v)))

    def measure(z, neighbors=True):
        p = expit(z @ w + intercept)
        if not neighbors:
            return float(p.mean())
        votes = np.zeros(4096)
        for basis, occupancy in groups:
            similar = np.argpartition(z @ basis, -8, axis=-1)[:, -8:]
            votes += occupancy[similar].mean(axis=1) / len(groups)
        return p.reshape(64, 64), votes.reshape(64, 64)

    return measure
