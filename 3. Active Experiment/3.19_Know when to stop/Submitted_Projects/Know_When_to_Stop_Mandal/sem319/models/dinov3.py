"""DINOv3-L/16 and the two linear heads used for each exposure and held specimen."""

import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import OptimizeWarning
from scipy.special import expit

from ..files import check, checked, sha
from ..pixels import interpolate

CHECKPOINT = "45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941"
C_VALUES = (0.001, 0.021544346900318832, 0.46415888336127775)
MODEL = "vit_large_patch16_dinov3.lvd1689m"


class Encoder:
    """One local DINOv3 encoder. No update, target fitting, or pooled normalization."""

    def __init__(self, path, device):
        import timm
        import torch
        from safetensors.torch import load_file

        checked(path, CHECKPOINT)
        if device == "mps":
            check(
                torch.backends.mps.is_available(),
                "MPS unavailable. Supply --device cpu or cuda.",
            )
            torch.mps.manual_seed(17)
        if device == "cuda":
            check(
                torch.cuda.is_available(),
                "CUDA unavailable. Supply --device cpu or mps.",
            )
        torch.set_num_threads(4)
        torch.manual_seed(17)
        self.device = device
        self.torch = torch
        net = timm.create_model(
            MODEL, pretrained=False, num_classes=0, dynamic_img_size=True
        )
        net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        self.net = net.eval().requires_grad_(False).to(device)
        check(
            net.num_prefix_tokens == 5 and len(net.blocks) == 24, "Unexpected encoder"
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def __call__(self, image):
        from sklearn.preprocessing import normalize

        check(image.shape == (1024, 1024) and image.dtype == np.uint8, "Wrong image")
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor(image.astype(np.float32) / 255, device=self.device)
            tokens = self.net.forward_features(
                ((x - self.mean) / self.std).unsqueeze(0)
            )
            if isinstance(self.net.norm, torch.nn.Identity):
                tokens = self.net.fc_norm(tokens)
            z = tokens[0, self.net.num_prefix_tokens :].cpu().numpy()
        check(z.shape == (4096, 1024) and np.isfinite(z).all(), "Invalid features")
        return normalize(z, norm="l2", axis=1)


def positions(regions, seed):
    """One draw in each 16-square tile. Reuse coordinates between acquisitions."""
    rng = np.random.default_rng(seed)
    top_left = np.indices((64, 64)).reshape(2, -1).T * 16
    result = {}
    for r in regions:
        points = top_left + rng.integers(16, size=top_left.shape)
        result[r["roi"]] = tuple(points.T)
    return result


def classifier(c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=2000,
                    tol=1.0e-6,
                    n_jobs=1,
                ),
            ),
        ]
    )


def train(features, targets, subset, c):
    names = list(subset)
    check(len(names) in (4, 8) and len(names) == len(set(names)), "Bad training subset")
    samples = np.concatenate([features[n] for n in names])
    labels = np.concatenate([targets[n] for n in names])
    with warnings.catch_warnings():
        # The pinned sklearn passes a retired SciPy logging option.
        # Keep convergence and every other optimizer warning visible.
        warnings.filterwarnings(
            "ignore",
            "^Unknown solver options: iprint$",
            OptimizeWarning,
            r"sklearn\.linear_model\._logistic",
        )
        model = classifier(c).fit(samples, labels)
    check(model[1].n_iter_[0] < model[1].max_iter, "Probe has not converged")
    return model


def grid(model, features):
    return model.decision_function(features).reshape(64, 64).astype(np.float32)


def save_model(model, path):
    np.savez(
        path,
        mean=model[0].mean_,
        scale=model[0].scale_,
        coef=model[1].coef_,
        intercept=model[1].intercept_,
    )


def smooth(image, sd):
    """Gaussian in registered pixels. Rounding is part of the fixed preprocessing."""
    if (
        image.shape != (1024, 1024)
        or image.dtype != np.uint8
        or not np.isfinite(sd)
        or sd < 0
    ):
        raise ValueError("Require a 1024-square uint8 input and nonnegative sigma")
    if not sd:
        return image
    a = ndi.gaussian_filter(image.astype(float), sd, mode="reflect", truncate=4.0)
    return np.rint(a).clip(0, 255).astype(np.uint8)


def train_fold(training, held, view, draws, labels, embeddings, dest):
    """Only these eight rows are allowed to contribute features, labels or choices."""
    donors = sorted({r["specimen"] for r in training})
    check(held not in donors and len(donors) == 2 and len(training) == 8, "Donor scope")
    names = [r["roi"] for r in training]
    features = {name: embeddings[name, view] for name in names}
    truth = {name: labels[name] for name in names}
    y = {name: truth[name][draws[name]].astype(int) for name in names}
    loss = [[] for c in C_VALUES]
    inner = []
    for src, dst in (donors, donors[::-1]):
        fit_names = [r["roi"] for r in training if r["specimen"] == src]
        valid_names = [r["roi"] for r in training if r["specimen"] == dst]
        check(
            not set(fit_names) & set(valid_names)
            and len(fit_names) == len(valid_names) == 4,
            "Split failure",
        )
        for i, c in enumerate(C_VALUES):
            model = train(features, y, fit_names, c)
            for name in valid_names:
                estimate = expit(interpolate(grid(model, features[name]))).mean(
                    dtype=float
                )
                error = 100.0 * abs(estimate - truth[name].mean())
                inner.append(
                    {
                        "held": held,
                        "view": view,
                        "source": src,
                        "validate": dst,
                        "roi": name,
                        "C": c,
                        "error_pp": float(error),
                    }
                )
                loss[i].append(error)
    avg = np.mean(loss, axis=1)
    c = C_VALUES[int(np.argmin(avg))]
    model = train(features, y, names, c)
    # The second head fixes regularisation in advance. It sees the same sampled labels.
    fixed = model if c == C_VALUES[0] else train(features, y, names, C_VALUES[0])
    files = {}
    for kind, head in (("original", model), ("fixed", fixed)):
        path = dest / f"{held}__{view}__{kind}.npz"
        save_model(head, path)
        files[path.name] = sha(path)
    metadata = {
        "held_out": held,
        "view": view,
        "donors": donors,
        "train_rois": names,
        "selected_C": c,
        "fixed_C": C_VALUES[0],
        "losses": avg.tolist(),
        "files": files,
    }
    return (model, fixed), metadata, inner
