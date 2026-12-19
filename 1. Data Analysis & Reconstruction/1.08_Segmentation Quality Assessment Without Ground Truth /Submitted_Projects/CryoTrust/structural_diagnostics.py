"""Display-only evidence adapted from Chelsea Zhao's visible_damage/structural_trial.py (19c85b6)."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from viewer_data import SLOTS, load_case, manifest


def pixel_size(path):
    """Read TIFF ImageDescription spacing in metres. Never infer scale from a preview."""
    with Image.open(path) as image:
        description = getattr(image, 'tag_v2', {}).get(270)
    try:
        size = json.loads(description)['pixel_size']
        values = size['x'], size['y']
        if any(type(v) not in (int, float) for v in values):
            return None
        dx, dy = (v * 1e6 for v in values)
        if all(math.isfinite(v) and v > 0 for v in (dx, dy, dx * dy)):
            return dx, dy
    except (ValueError, TypeError, KeyError, OverflowError):
        pass
    return None


def agreement(rows, masks, label, name, threshold, margin):
    """Compare each mask with the consensus strength of the remaining three."""
    binary = {s: masks[s] == label for s in SLOTS}
    areas = {s: np.count_nonzero(b) for s, b in binary.items()}
    eligible = sum(n > 0 for n in areas.values()) >= 3
    if eligible:
        dice = {(a, b): 2 * np.count_nonzero(binary[a] & binary[b]) / (areas[a] + areas[b])
                for a, b in combinations(SLOTS, 2)}
    for s, row in rows.items():
        own = peers = flag = None
        if eligible:
            own = float(np.mean([v for pair, v in dice.items() if s in pair]))
            peers = float(np.mean([v for pair, v in dice.items() if s not in pair]))
            flag = int(peers >= threshold and peers - own >= margin)
        row[name + '_own'] = own
        row[name + '_peers'] = peers
        row[name + '_flag'] = flag


def boundary_signal(grey, mask):
    """Pool horizontal and vertical transitions with a parallel neighbour on each side."""
    jumps = []
    for g, m in ((grey, mask), (grey.T, mask.T)):
        left, right = m[:, 1:-2], m[:, 2:-1]
        y, x = np.where(((left == 2) & (right == 3)) | ((left == 3) & (right == 2)))
        jumps.append(abs(g[y, x+1] - g[y, x+2]) -
                     .5 * (abs(g[y, x] - g[y, x+1]) + abs(g[y, x+2] - g[y, x+3])))
    values = np.concatenate(jumps)
    return dict(samples=int(values.size), local=float(values.mean()) if values.size else None)


def lower_surface(mask, spacing):
    """Count attached film from the bottommost lamella or defect pixel per column."""
    tissue = (mask == 2) | (mask == 3)
    bottom = len(mask) - 1 - tissue[::-1].argmax(axis=0)
    x = np.flatnonzero(tissue.any(axis=0) & (bottom < len(mask) - 1))
    y = bottom[x]
    thickness = np.zeros(len(x), dtype=int)
    live = np.arange(len(x))
    while live.size:
        below = y[live] + 1 + thickness[live]
        valid = below < len(mask)
        live = live[valid]
        live = live[mask[below[valid], x[live]] == 1]
        thickness[live] += 1

    # Keep gaps within the film span. Exclude clipped columns and detached film.
    anchors = np.flatnonzero(thickness)
    span = slice(anchors[0], anchors[-1] + 1) if anchors.size else slice(0, 0)
    y, x = y[span], x[span]
    edge = mask[y, x] == 3
    vacuum = mask[y + 1, x] == 4
    edges = int(edge.sum())
    low = supported = area = None
    if spacing is not None:
        dx, dy = spacing
        film = thickness[span] * dy
        thin = film < .25
        low = int(thin.sum())
        supported = int((edge & (vacuum | ((film > 0) & thin))).sum())
        area = np.count_nonzero(mask == 3) * dx * dy
    return dict(edge_cols=edges, supported_cols=supported, exposed_cols=int((vacuum & ~edge).sum()),
                low_cols=low, span_cols=len(x), defect_um2=area,
                gis=supported / edges if edges and supported is not None else None)


def diagnostics(image, masks, spacing):
    """Consume validated native arrays only. Missing evidence stays null in JSON."""
    lo, hi = np.percentile(image, (1, 99))
    grey = np.clip((image.astype(float) - lo) / max(hi - lo, 1.), 0, 1)
    dx, dy = spacing or (None, None)
    rows = {s: dict(dx_um=dx, dy_um=dy, **lower_surface(masks[s], spacing),
                    **boundary_signal(grey, masks[s])) for s in SLOTS}
    agreement(rows, masks, 2, 'lam', .95, .05)
    agreement(rows, masks, 1, 'gis', .85, .10)
    return rows


def export(root, target):
    """Export a blind, score-free table without overwriting a previous run."""
    if target.exists():
        raise FileExistsError(target)
    rows = []
    for ident, item in manifest(root).items():
        image, masks = load_case(root, item)
        data = diagnostics(image, masks, pixel_size(root / item['image']))
        rows.extend(dict(image_id=ident, label=s, bits=image.itemsize * 8, **data[s]) for s in SLOTS)
    with target.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(f'Exported {export(args.dataset, args.output)} candidate rows to {args.output}')
