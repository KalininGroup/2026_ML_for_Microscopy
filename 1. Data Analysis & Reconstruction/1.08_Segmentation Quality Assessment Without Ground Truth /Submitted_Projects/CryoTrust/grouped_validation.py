"""Blind Dataset 3 similarity split adapted from Chelsea Zhao's split_check.py (19c85b6)."""
from collections import Counter
import random

import numpy as np
from PIL import Image

from viewer_data import ATOL, RESEARCH, SLOTS, TIE_POLICY, records, unique_rows

RULES = ('boundary', 'standard', 'high_vac', 'three_way', 'equal', 'vac_area')
SEED = 18169
THRESHOLD = .93


def thumbnail(image):
    # Convert before resizing to preserve 16-bit intensities through BOX averaging.
    return np.asarray(Image.fromarray(image).convert('F').resize((96, 64), Image.Resampling.BOX))


def similarity(frames):
    """Maximum centered correlation over both directions and 63 translations."""
    x = np.asarray(frames, dtype=float)

    def center(window):
        flat = window.reshape(len(x), -1)
        flat = flat - flat.mean(1, keepdims=True)
        return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)

    base = center(x[:, 3:61, 4:92])
    sim = np.zeros((len(x), len(x)))
    for dy in range(-3, 4):
        for dx in range(-4, 5):
            shifted = center(x[:, 3+dy:61+dy, 4+dx:92+dx])
            np.maximum(sim, base @ shifted.T, out=sim)
    return np.maximum(sim, sim.T)


def components(sim):
    # Keep the study's ordered union labels. Renumbering before shuffling changes the split.
    groups = np.arange(len(sim))
    for i, j in zip(*np.where(np.triu(sim >= THRESHOLD, 1))):
        groups[groups == groups[j]] = groups[i]
    return groups


def partition(groups, bits, size=51, sixteen=8):
    """First seeded whole-group subset satisfying both quotas, without reference labels."""
    keys = sorted(set(groups))
    random.Random(SEED).shuffle(keys)
    ways = {(0, 0): []}
    for key in keys:
        subset = bits[groups == key]
        for (n, m), chosen in list(ways.items()):
            total = n + len(subset)
            deep = m + int(np.count_nonzero(subset == 16))
            if total <= size and deep <= sixteen:
                ways.setdefault((total, deep), chosen + [key])
    if (size, sixteen) not in ways:
        raise ValueError('No whole-group partition satisfies both validation quotas')
    return np.isin(groups, ways[size, sixteen])


def validate_split(split, depths):
    ids = sorted(depths)
    if split.keys() != depths.keys() or Counter(depths.values()) != {8: 141, 16: 28}:
        raise ValueError('Expected the complete Dataset 3 cohort and bit depths')
    for i, r in split.items():
        if (set(r) != {'image_id', 'bits', 'group', 'split'} or r['image_id'] != i
                or str(depths[i]) != r['bits'] or not r['group'].isdigit()
                or not 0 <= int(r['group']) < len(ids)):
            raise ValueError(f'{i} · invalid split metadata')
    groups = np.array([int(split[i]['group']) for i in ids])
    val = partition(groups, np.array([depths[i] for i in ids]))
    if any(split[i]['split'] != ('validation' if v else 'development') for i, v in zip(ids, val)):
        raise ValueError('Split differs from the seeded whole-group partition')


def split_frames(frames, depths):
    ids = sorted(frames)
    sim = similarity([frames[i] for i in ids])
    groups = components(sim)
    val = partition(groups, np.array([depths[i] for i in ids]))
    split = {i: dict(image_id=i, group=str(k), bits=str(depths[i]),
                     split='validation' if v else 'development')
             for i, k, v in zip(ids, groups, val)}
    validate_split(split, depths)
    stats = dict(seed=SEED, threshold=THRESHOLD, groups=len(set(groups)),
                 largest_group=max(Counter(groups).values()), validation_groups=len(set(groups[val])),
                 max_cross_similarity=float(sim[val][:, ~val].max()), rules=list(RULES))
    return list(split.values()), stats


def check_methods(meta):
    if meta['cases'] != 169 or meta.get('tie_policy') != TIE_POLICY:
        raise ValueError('Grouped validation needs all 169 cases and the current tie policy')
    for name in RESEARCH:
        info = meta['methods'].get(name, {})
        if info.get('direction') != 'higher' or info.get('tie_atol') != ATOL:
            raise ValueError('Grouped validation requires both methods from --research-bundle')


def checked_tables(folder, meta, runs):
    """Validate split membership and all six fixed rules before any reference access."""
    check_methods(meta)
    split = unique_rows(folder/'split.csv')
    validate_split(split, {i: int(rows[0]['bits']) for i, rows in runs[RESEARCH[0]].items()})
    info = meta['grouped']
    groups = Counter(r['group'] for r in split.values())
    held = {r['group'] for r in split.values() if r['split']=='validation'}
    if (info['seed'] != SEED or info['threshold'] != THRESHOLD or info['rules'] != list(RULES)
            or info['groups'] != len(groups) or info['largest_group'] != max(groups.values())
            or info['validation_groups'] != len(held)
            or not 0 <= info['max_cross_similarity'] < THRESHOLD):
        raise ValueError('Invalid similarity group summary')
    scores = {}
    for r in records(folder/'trials.csv'):
        pair = r['image_id'], r['label']
        if (set(r) != {'image_id', 'label', *RULES} or pair in scores
                or pair[0] not in split or pair[1] not in tuple(SLOTS)):
            raise ValueError('Invalid or duplicate trial candidate')
        scores[pair] = [float(r[k]) for k in RULES]
        if not np.isfinite(scores[pair]).all():
            raise ValueError('Non-finite trial score')
    if len(scores) != 4*len(split):
        raise ValueError('Incomplete trial scores')
    for method, rule in zip(RESEARCH, ('boundary', 'three_way')):
        for i, rows in runs[method].items():
            for row in rows:
                if scores[i, row['label']][RULES.index(rule)] != row['_utility']:
                    raise ValueError(f'{i} · {rule} differs from the viewer')
    return split, scores
