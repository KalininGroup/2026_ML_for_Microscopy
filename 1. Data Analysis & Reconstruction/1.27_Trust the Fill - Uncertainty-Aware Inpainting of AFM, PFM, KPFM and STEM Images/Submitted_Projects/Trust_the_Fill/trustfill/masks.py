"""Six deterministic mask geometries for local holdouts."""

import numpy as np
from scipy import ndimage
from skimage.draw import line


def _blobs(shape, rng):
    proposal = np.zeros(shape, dtype=bool)
    disks = []
    count = max(1, round(37 * proposal.size / (256 * 256)))
    for _ in range(count):
        radius = int(rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6]))
        row = int(rng.integers(shape[0]))
        col = int(rng.integers(shape[1]))
        top, bottom = max(0, row - radius), min(shape[0], row + radius + 1)
        left, right = max(0, col - radius), min(shape[1], col + radius + 1)
        yy, xx = np.ogrid[top:bottom, left:right]
        proposal[top:bottom, left:right] |= (yy - row) ** 2 + (
            xx - col
        ) ** 2 <= radius**2
        disks.append([row, col, radius])
    return proposal, {"disks": disks}


def _lakes(shape, rng):
    proposal = np.zeros(shape, dtype=bool)
    areas = rng.pareto(1.2, rng.integers(3, 9)) + 1
    areas *= rng.uniform(0.02, 0.07) * proposal.size / areas.sum()
    roughness = ndimage.gaussian_filter(rng.normal(size=shape), 2) * 6
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    regions = []
    for area in sorted(areas, reverse=True):
        ratio = rng.uniform(1.3, 2.5)
        major = np.sqrt(area * ratio / np.pi)
        minor = major / ratio
        row, col = rng.uniform(0.1, 0.9, size=2) * shape
        angle = rng.uniform(0, np.pi)
        u = (xx - col) * np.cos(angle) + (yy - row) * np.sin(angle)
        v = -(xx - col) * np.sin(angle) + (yy - row) * np.cos(angle)
        distance = np.hypot(u / major, v / minor)
        proposal |= distance + roughness / max(major, 4) < 1
        regions.append(
            [round(float(value), 8) for value in (row, col, major, minor, angle)]
        )
    return proposal, {"regions": regions}


def _random_lines(shape, rng):
    proposal = np.zeros(shape, dtype=bool)
    segments = []
    for _ in range(48):
        start = rng.integers(shape)
        direction = rng.integers(3)
        width = 1
        if direction == 0:
            end = (start[0], shape[1] - 1)
            start[1] = 0
            width = int(rng.choice([1, 1, 2, 3]))
        elif direction == 1:
            end = (shape[0] - 1, start[1])
            start[0] = 0
            width = int(rng.choice([1, 1, 2, 3]))
        else:
            angle = rng.uniform(0, 2 * np.pi)
            length = rng.uniform(0.23, 1.17) * min(shape)
            displacement = length * np.array([np.sin(angle), np.cos(angle)])
            end = (start + displacement).clip(0, np.array(shape) - 1).astype(int)
        yy, xx = line(*start, *end)
        if direction == 0:
            yy = np.minimum(yy + np.arange(width)[:, None], shape[0] - 1)
        elif direction == 1:
            xx = np.minimum(xx + np.arange(width)[:, None], shape[1] - 1)
        if proposal[yy, xx].mean() > 0.2:
            continue
        proposal[yy, xx] = True
        segments.append([*map(int, start), *map(int, end), width])
        if proposal.mean() >= 0.08:
            break
    return proposal, {"segments": segments}


_GEOMETRIC = {"blobs": _blobs, "lakes": _lakes, "random_lines": _random_lines}
_CUTOFF_FRACTIONS = (0.30, 0.20, 0.40, 0.10, 0.50)


def proposals(kind, visible, rng, replicate):
    """Yield a bounded sequence of geometry candidates for one replicate."""
    if kind == "cutoff":
        rows = np.flatnonzero(visible.any(axis=1))
        if rows.size < 2:
            return
        prefix = int(rows[-1] + 1)
        fraction = _CUTOFF_FRACTIONS[replicate]
        target = round(prefix * (1 - fraction))
        # Advancing past a row without observations gives the same holdout.
        starts = sorted(rows[1:].tolist(), key=lambda row: (abs(row - target), row))
        for start in starts[: len(_CUTOFF_FRACTIONS)]:
            proposal = np.zeros_like(visible)
            proposal[start:] = True
            yield (
                proposal,
                {
                    "start_row": start,
                    "measured_prefix_rows": prefix,
                    "target_fraction": fraction,
                },
            )
        return

    for index in range(4):
        if kind in _GEOMETRIC:
            proposal, geometry = _GEOMETRIC[kind](visible.shape, rng)
        elif kind == "scan_lines":
            proposal = np.zeros_like(visible)
            measured = np.flatnonzero(visible.any(axis=1))
            rows = rng.choice(measured, size=max(1, len(measured) // 2), replace=False)
            proposal[rows] = True
            geometry = {"rows": sorted(rows.tolist())}
        else:
            # Uniform sample without replacement from the originally observed pixels.
            positions = np.flatnonzero(visible)
            count = max(1, round(0.30 * positions.size))
            proposal = np.zeros_like(visible)
            proposal.flat[rng.choice(positions, size=count, replace=False)] = True
            geometry = {"target_visible_fraction": 0.30}
        yield proposal, {**geometry, "proposal_index": index}
