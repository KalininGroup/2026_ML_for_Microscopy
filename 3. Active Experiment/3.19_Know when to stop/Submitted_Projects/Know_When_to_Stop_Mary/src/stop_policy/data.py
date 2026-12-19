"""Image normalisation, random crops and augmentation.

The order of random-number calls matches the original notebook, so training
with the same seed reproduces the same batches (up to GPU nondeterminism).
"""

import numpy as np

from . import config as C


def normalise(img):
    """Scale to 0..1 using the 1st and 99th percentiles, clip, float32."""
    img = np.asarray(img)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def load_items(dataset, regions, views, device):
    """List of (normalised image tensor, mask tensor) on the device, one per region x view."""
    import torch

    items = []
    for r in regions:
        m = torch.tensor(dataset.label(r["roi"]).astype(np.float32)).to(device)
        for v in views:
            items.append((torch.tensor(normalise(dataset.image(r["roi"], v))).to(device), m))
    return items


def sample_batch(items, n=C.BATCH, patch=C.PATCH):
    """n random patch x patch crops; image and mask cropped at the same place."""
    import torch

    xs, ys = [], []
    for _ in range(n):
        x, m = items[np.random.randint(len(items))]
        i = np.random.randint(0, x.shape[0] - patch + 1)
        j = np.random.randint(0, x.shape[1] - patch + 1)
        xs.append(x[i:i + patch, j:j + patch])
        ys.append(m[i:i + patch, j:j + patch])
    return torch.stack(xs)[:, None], torch.stack(ys)[:, None]


def augment(x, y):
    """Random flips, 90-degree rotation, per-sample contrast and brightness."""
    import torch

    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    c = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(*C.CONTRAST)
    b = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(-C.BRIGHTNESS, C.BRIGHTNESS)
    return (x - 0.5) * c + 0.5 + b, y


def augment_noise(x, y):
    """augment() plus Gaussian grain with a random sigma per sample."""
    import torch

    x, y = augment(x, y)
    sigma = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(0, C.NOISE_MAX)
    return x + torch.randn_like(x) * sigma, y
