"""Prioritize nonoverlapping tiles by predicted errors per pixel or voxel."""
import numpy as np

TILE = {"sem": (1, 64, 64), "cryo": (8, 32, 32), "ct": (32, 32, 32)}
SEED = 20261217


class Grid:
    def __init__(self, dataset, shape):
        self.shape = (
            tuple(map(int, shape)) if len(shape) == 3 else (1, *map(int, shape))
        )
        self.tile = TILE[dataset]
        z, y, x = self.shape
        a, b, c = self.tile
        if min(self.shape) <= 0:
            raise ValueError("Expected a nonempty field")
        self.nz = (z + a - 1) // a
        self.ny, self.nx = (y + b - 1) // b, (x + c - 1) // c
        self.size = z * y * x
        sizes = [
            np.minimum(w, n - np.arange(0, n, w)) for n, w in zip(self.shape, self.tile)
        ]
        self.cost = (
            sizes[0][:, None, None] * sizes[1][None, :, None] * sizes[2][None, None, :]
        ).ravel()
        assert self.cost.sum() == self.size
        self.tie = np.random.default_rng(SEED).permutation(len(self.cost))

    def bin(self, values):
        a, b, c = self.tile
        z, y, x = self.shape
        if values.ndim == 2:
            values = values[None]
        if values.shape != (z, y, x):
            raise ValueError("Misaligned map")
        dtype = np.float64 if values.dtype.kind == "f" else np.int64
        if y % b or x % c:
            plane = np.add.reduceat(values, np.arange(0, x, c), axis=2, dtype=dtype)
            plane = np.add.reduceat(plane, np.arange(0, y, b), axis=1, dtype=dtype)
        else:
            plane = values.reshape(z, self.ny, b, self.nx, c).sum((2, 4), dtype=dtype)
        return np.add.reduceat(plane, np.arange(0, z, a), axis=0).ravel()

    def order(self, score):
        if (
            score.shape != self.cost.shape
            or not np.isfinite(score).all()
            or score.min() < 0
        ):
            raise ValueError("Bad tile scores")
        return np.lexsort((self.tie, -score / self.cost))

    def queue(self, score, metadata, limit=1.0):
        order = self.order(score)
        used = 0
        for j, idx in enumerate(order):
            used += int(self.cost[idx])
            if used > self.size * limit:
                break
            pos = tuple(
                i * w
                for i, w in zip(
                    np.unravel_index(idx, (self.nz, self.ny, self.nx)), self.tile
                )
            )
            end = tuple(min(p + w, n) for p, w, n in zip(pos, self.tile, self.shape))
            yield dict(
                **metadata,
                priority=j + 1,
                z0=pos[0],
                y0=pos[1],
                x0=pos[2],
                z1=end[0],
                y1=end[1],
                x1=end[2],
                expected_errors=round(float(score[idx]), 4),
                cost=int(self.cost[idx]),
                cumulative=used / self.size,
            )


def export_sem_queue(directory):
    """Use only blind outputs from a standard three-machine review."""
    import csv

    from PIL import Image

    with (directory / "quality.csv").open(newline="") as f:
        quality = list(csv.DictReader(f))
    position = next(r["position"] for r in quality if r["rank"] == "1")
    with Image.open(directory / (position + "_risk.png")) as im:
        risk = np.array(im)
    grid = Grid("sem", risk.shape)
    scores = grid.bin(risk) / 255
    regions = list(
        grid.queue(scores, dict(dataset="sem", case="SEM", candidate=position), limit=1)
    )
    with (directory / "regions.csv").open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=regions[0].keys())
        out.writeheader()
        out.writerows(regions)
