"""Recompute Dataset 3 selector aggregates locally with reconstructed grouped folds."""
import argparse
import csv
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import sem_select

ROOT = Path(__file__).resolve().parent
SOURCES = ('proofread', 'model_1', 'model_2', 'model_3')
SPLIT_SHA256 = 'f5cdd424f3cc7527efd7028404dbf7b6b9174bdbae0508d4d3f10a58f25741c8'


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row['image_id']: row for row in rows}
    if len(rows) != 169 or len(indexed) != len(rows):
        raise ValueError('Expected 169 distinct Dataset 3 image IDs')
    return indexed


def grouped_folds(groups, bits, count):
    """Reconstruct the balancing rule from experiments/visible_damage/identity_trial.py."""
    keys = sorted(set(groups))
    random.Random(18169).shuffle(keys)
    sizes = np.zeros((count, 2))
    folds = np.full(len(groups), -1)
    for group in sorted(keys, key=lambda g: -np.sum(groups == g)):
        mask = groups == group
        delta = np.array([mask.sum(), (mask & (bits == 16)).sum()])
        slot = np.argmin(((sizes + delta)**2 - sizes**2) @ np.array([1., 2.]))
        sizes[slot] += delta
        folds[mask] = slot
    if np.any(folds < 0) or np.any(sizes[:, 0] == 0):
        raise ValueError('Incomplete grouped split')
    return folds


def pixels(path):
    with Image.open(path) as im:
        return np.asarray(im, dtype=np.uint8)


def mean_iou(reference, candidate):
    """Average over classes present in either mask, including background."""
    counts = np.bincount((5 * reference + candidate).ravel(), minlength=25).reshape(5, 5)
    overlap = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - overlap
    return round(float(np.mean(overlap[union > 0] / union[union > 0])), 7)


def features(root, row, key):
    paths = [root / row['label_' + k] for k in 'ABCD']
    image = root / row['image']
    four = sem_select.read_frame(image, paths)
    labels = [SOURCES.index(key[k]) for k in 'ABCD']
    if sorted(labels) != list(range(4)):
        raise ValueError('Expected exactly one mask from each source')
    ref, *models = [paths[i] for i in np.argsort(labels)]
    # Exclude the proofread candidate before computing relative measurements.
    three = sem_select.read_frame(image, models)
    human = pixels(ref)
    return four, labels, three, [mean_iou(human, pixels(m)) for m in models]


def evaluate(groups, bits, arrays, count):
    folds = grouped_folds(groups, bits, count)
    x, labels, q, targets = arrays
    matrix = np.zeros((4, 4), dtype=int)
    errors = np.zeros(5, dtype=int)
    ranks = np.zeros(4, dtype=int)
    selected, best, ordered = [], [], []
    for fold in range(count):
        train = folds != fold
        if np.intersect1d(groups[train], groups[~train]).size:
            raise ValueError('A similarity group crosses a fold boundary')
        model = sem_select.fit(x[train], labels[train], q[train], targets[train])
        for i in np.flatnonzero(~train):
            score, predicted = sem_select.predict(model, x[i])
            if None in predicted or not np.isfinite(score).all():
                raise ValueError('Unresolved assignment in benchmark replay')
            np.add.at(matrix, (labels[i], predicted), 1)
            errors[np.count_nonzero(labels[i] != predicted)] += 1
            ranks[np.count_nonzero(score > score[labels[i] == 0][0])] += 1
            if count == 10:
                quality, _ = sem_select.predict(model, q[i])
                if not np.isfinite(quality).all() or len(set(quality)) != 3:
                    raise ValueError('Unresolved quality ranking in benchmark replay')
                selected.append(targets[i, quality.argmax()])
                best.append(targets[i].max())
                ordered.append(np.array_equal(np.argsort(-quality), np.argsort(-targets[i])))
    result = dict(matrix=matrix.tolist(), errors=errors.tolist(), ranks=ranks.tolist())
    if count == 10:
        loss = np.subtract(best, selected)
        result['quality'] = dict(best=int((loss == 0).sum()), ordered=sum(ordered),
                                 within_one_point=int((loss <= .01).sum()),
                                 mean_iou=round(float(np.mean(selected)), 4),
                                 oracle_iou=round(float(np.mean(best)), 4))
    return result


def replay(root, split_path, workers):
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != SPLIT_SHA256:
        raise ValueError('Expected the verified Dataset 3 split.csv')
    split = records(split_path)
    data, keys = records(root / 'data.csv'), records(root / 'key.csv')
    if data.keys() != keys.keys() or data.keys() != split.keys():
        raise ValueError('Manifest, reference and split IDs must match')
    ids = sorted(data)
    groups = np.array([int(split[i]['group']) for i in ids])
    bits = np.array([int(split[i]['bits']) for i in ids])
    with ThreadPoolExecutor(workers) as pool:
        cases = pool.map(lambda i: features(root, data[i], keys[i]), ids)
        arrays = tuple(map(np.asarray, zip(*cases)))
    return {str(n): evaluate(groups, bits, arrays, n) for n in (20, 10)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    results = replay(args.dataset, args.split, args.workers)
    print(json.dumps(results, indent=2))
    if results != json.loads((ROOT / 'source_benchmark.json').read_text()):
        raise SystemExit('Aggregates differ from the dashboard benchmark')
    print('Verified both selector modes on 169 frames across 67 similarity groups.')
