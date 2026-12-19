"""V1 uses separated spots. V2 and later mix training warps and rendered scenes."""

import numpy as np
from exchange import inputs
from scipy.ndimage import gaussian_filter
from train import SITES, data, norm, targets


def random_scene(r, multi):
    p = []
    for xy in r.uniform(0, 255, (400, 2)):
        if not p or np.min(np.sum((p - xy) ** 2, axis=1)) > 16**2:
            p.append(xy)
        if len(p) == 108:
            break
    im = np.zeros((256, 256), "f")
    group = []
    for x, y in p:
        site = r.choice(SITES)
        amp = r.uniform(0.8, 1.2) * (1.55 if site == "In" else 1)
        group.append(dict(x_px=x, y_px=y, site=site))
        for i in (int(x), int(x) + 1):
            for j in (int(y), int(y) + 1):
                im[j, i] += amp * (1 - abs(x - i)) * (1 - abs(y - j))
    im = gaussian_filter(im, r.uniform(3.2, 6.4))
    im += im.std() * r.uniform(0.02, 0.55) * r.standard_normal(im.shape)
    return norm(im), targets(group, 0.099172, multi)


def pool(folder, version, seed, warped):
    r = np.random.default_rng(seed + 123)
    multi = version >= 3
    x, y = map(np.stack, zip(*(random_scene(r, multi) for _ in range(128))))
    if version >= 2:
        meta = inputs(folder)
        chosen = r.choice(meta, size=64, replace=len(meta) < 64)
        x[1::2], y[1::2] = data(folder, chosen, multi)
        x[0::2], y[0::2] = data(
            warped, r.choice(inputs(warped), size=64, replace=False), multi
        )
    return x, y
