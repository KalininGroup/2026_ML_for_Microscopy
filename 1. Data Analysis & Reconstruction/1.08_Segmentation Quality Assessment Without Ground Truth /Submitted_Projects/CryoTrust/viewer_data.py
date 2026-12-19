"""Blind inputs and score-specific review queues for the Dataset 3 viewer."""
import csv
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
from review import read

SLOTS = 'ABCD'
METHODS = ('score', 'contrast')
RESEARCH = ('boundary_blend', 'chelsea_three_way')
TIE_POLICY = 'reference-v1'
ATOL = 1e-12


def tie_tolerance(method):
    """Do not assume an arbitrary imported measurement uses normalized units."""
    return ATOL if method in METHODS + RESEARCH else 0.0


def rank_span(scores, value, tolerance):
    """Best and worst possible ranks relative to this candidate, without chaining."""
    first = 1 + sum(value < s - tolerance for s in scores)
    last = sum(s >= value - tolerance for s in scores)
    return first, last


def leader_count(scores, tolerance):
    """Scores are ordered best first. Never chain nearly equal neighbors."""
    return rank_span(scores, scores[0], tolerance)[1]


def records(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)) or not all(fields):
            raise ValueError(f'{Path(path).name} needs unique, named columns')
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f'{Path(path).name} has an incomplete or overlong row')
        return rows


def unique_rows(path):
    rows = records(path)
    if rows and 'image_id' not in rows[0]:
        raise ValueError(f'{path.name} needs image_id')
    index = {r['image_id']: r for r in rows}
    if not rows or len(index) != len(rows) or not all(index):
        raise ValueError(f'{path.name} needs unique, nonempty image IDs')
    return index


def manifest(root):
    return unique_rows(root / 'data.csv')


def load_case(root, item):
    """Keep the original display order even if the winning slot changes."""
    def load(key):
        try:
            return read(root / item[key])
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"{item['image_id']} · {key} could not be loaded") from exc

    image = load('image')
    masks = {}
    for slot in SLOTS:
        mask = load('label_' + slot)
        if (image.shape != mask.shape or mask.dtype.kind not in 'uib'
                or mask.min() < 0 or mask.max() > 4):
            raise ValueError(f"{item['image_id']} · invalid shape or class in mask {slot}")
        masks[slot] = mask
    return image, masks


def vacuum_statistics(image, masks):
    """Measure class 4 on native SEM values before preview conversion.

    Match the visible-damage class trial's whole-image normalization. Display
    positive population SD. The trial uses its negative as a ranking feature.
    """
    low, high = np.percentile(image, (1, 99))
    scale = max(1., high - low)
    stats = {}
    for slot in SLOTS:
        values = image[masks[slot] == 4].astype(float)
        if not values.size:
            stats[slot] = dict(pixels=0, mean=None, sd=None)
            continue
        values -= low
        values /= scale
        np.clip(values, 0, 1, out=values)
        stats[slot] = dict(pixels=int(values.size), mean=float(values.mean()), sd=float(values.std()))
    return stats


def display_image(image):
    if image.dtype == np.uint8:
        return image
    low, high = np.percentile(image, (1, 99))
    scaled = (image.astype(float) - low) / max(1., high - low)
    return np.rint(255 * scaled.clip(0, 1)).astype('uint8')


def ranked_case(ident, rows, method, mean, *, lower=False, method_id=None):
    ordered = sorted(rows, key=lambda r: r[method], reverse=not lower)
    best = ordered[0][method]
    gap = abs(best - ordered[1][method])
    if not math.isfinite(gap):
        raise ValueError(f'{ident} · invalid gap for {method}')
    tolerance = tie_tolerance(method_id or method)
    leaders = leader_count([-r[method] if lower else r[method] for r in ordered], tolerance)
    ranked = [dict(r, rank=i, method_score=r[method], tie_atol=tolerance,
                   tied_first=leaders > 1 and i <= leaders)
              for i, r in enumerate(ordered, 1)]
    return dict(id=ident, rows=ranked, gap=gap, mean=mean,
                missing=all(r['lamella_px'] == 0 for r in rows))


def priority_order(case):
    return not case['missing'], case['gap'], -case['mean']


def saved_runs(folder, index):
    """Read an intact quality.py output pair. Derive contrast from its evidence."""
    priority = unique_rows(folder / 'priority.csv')
    if 'top_two_gap' in next(iter(priority.values())):
        raise ValueError('Baseline CSV format detected. Use both files from quality.py.')
    by_id = defaultdict(list)
    allowed = {'image_id', 'batch', 'bits', 'rank', 'label', 'score', 'peer', 'edge',
               'starter', 'coverage', 'continuity', 'contrast', 'components',
               'lamella_px', 'defect_px', 'shape'}
    for raw in records(folder / 'ranking.csv'):
        # Keep annotations and unrelated columns out of the blind API and exports.
        r = {k: v for k, v in raw.items() if k in allowed}
        required = {'image_id', 'batch', 'bits', 'rank', 'label', 'score', 'peer',
                    'contrast', 'lamella_px', 'defect_px'}
        if not required.issubset(r):
            raise ValueError('Missing ranking columns. Use both files from quality.py.')
        for name in ('rank', 'bits', 'lamella_px', 'defect_px', 'components'):
            if name in r:
                r[name] = int(r[name])
        if r['bits'] not in (8, 16) or min(r['lamella_px'], r['defect_px'], r.get('components', 0)) < 0:
            raise ValueError(f"{r['image_id']} · invalid pixel counts or bit depth")
        for key in ('score', 'contrast', 'peer', 'coverage', 'continuity',
                    'edge', 'starter', 'shape'):
            if key not in r and key not in ('score', 'contrast', 'peer'):
                continue
            r[key] = float(r[key])
            if not math.isfinite(r[key]):
                raise ValueError(f"{r['image_id']} · non-finite {key}")
        by_id[r['image_id']].append(r)
    if not priority.keys() == by_id.keys() == index.keys():
        raise ValueError('The manifest, ranking and priority must cover the same cases')

    runs = {m: [] for m in METHODS}
    for ident, q in priority.items():
        rows = sorted(by_id[ident], key=lambda r: r['rank'])
        if (sorted(r['label'] for r in rows) != list(SLOTS)
                or [r['rank'] for r in rows] != [1, 2, 3, 4]
                or len({(r['batch'], r['bits']) for r in rows}) != 1
                or any(a['score'] < b['score'] for a, b in zip(rows, rows[1:]))):
            raise ValueError(f'{ident} · invalid candidate rows or ranks')
        batch = next((p for p in index[ident]['image'].split('/') if p.startswith('batch_')), '')
        if batch and batch != rows[0]['batch']:
            raise ValueError(f'{ident} · ranking batch differs from manifest')
        mean = float(q['mean_disagreement'])
        case = ranked_case(ident, rows, 'score', mean)
        if (not 0 <= mean <= .75 or float(q['gap']) < 0
                or str(case['missing']) != q['no_lamella_in_any']
                or not math.isclose(case['gap'], float(q['gap']), abs_tol=1e-10)):
            raise ValueError(f'{ident} · priority and ranking disagree')
        runs['score'].append(case)
        # Use original slot order when two contrast measurements are identical.
        slots = sorted(rows, key=lambda r: r['label'])
        runs['contrast'].append(ranked_case(ident, slots, 'contrast', mean))

    if runs['score'] != sorted(runs['score'], key=priority_order):
        raise ValueError('Unexpected combined queue order')
    runs['contrast'].sort(key=lambda c: (*priority_order(c), c['id']))
    return runs
