"""Generate independent procedural scenes for a controlled transfer exercise."""

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import save_dataset


def generate(out, seed=81418):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:96, :96]
    families = ("square", "triangular", "interface")
    levels = ("clean", "shot", "horizontal", "vertical", "defocus")

    def samples():
        for scene in range(24):
            family = families[scene % len(families)]
            spacing = rng.uniform(5.5, 9.0)
            i, j = np.mgrid[-9:10, -9:10]
            if family == "triangular":
                offsets = np.column_stack(((i + (j % 2) / 2).ravel(), 0.866 * j.ravel()))
            else:
                offsets = np.column_stack((i.ravel(), j.ravel())).astype(float)
            if family == "interface":
                offsets[:, 0] += np.where(offsets[:, 1] > 0, 0.35, 0)
                offsets[:, 1] *= 0.88
            angle = rng.uniform(0, np.pi)
            rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            xy = offsets @ rotate * spacing
            radius = rng.uniform(24, 39)
            keep = (xy[:, 0] ** 2 + (xy[:, 1] / 0.83) ** 2 < radius**2)
            keep &= rng.random(len(xy)) > 0.07
            xy = xy[keep] + 47.5 + rng.normal(0, 0.22, size=(keep.sum(), 2))
            clean = 0.28 + 0.0014 * xx + 0.08 * np.sin(yy / 10 + scene)
            for x, y in xy:
                width_x, width_y = rng.uniform(0.7, 1.55, 2)
                amplitude = rng.uniform(0.25, 1.05)
                clean += amplitude * np.exp(
                    -0.5 * (((xx - x) / width_x) ** 2 + ((yy - y) / width_y) ** 2)
                )
            views = (
                clean,
                rng.poisson(clean * 5) / 5,
                clean + rng.normal(0, 0.28, (96, 1)),
                clean + rng.normal(0, 0.28, (1, 96)),
                gaussian_filter(clean, 1.75) + rng.normal(0, 0.05, clean.shape),
            )
            prefix = "transfer" if seed == 81418 else f"transfer-{seed}"
            group = f"{prefix}-{family}-{scene:02d}"
            for level, image in zip(levels, views):
                yield {
                    "image_id": f"{group}-{level}",
                    "group_id": group,
                    "split": "test",
                    "domain": "procedural-transfer",
                    "noise_level": level,
                    "pixel_size_nm": "",
                    "source": f"transfer-fixture-seed-{seed}",
                    "image": image,
                    "xy": xy,
                }

    return save_dataset(samples(), out, {
        "dataset": "Procedural transfer scenes",
        "seed": seed,
        "purpose": "Controlled image-space transfer check, not a physical STEM simulation.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=81418)
    args = parser.parse_args()
    generate(args.out, args.seed)
